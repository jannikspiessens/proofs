use std::cell::RefCell;
use itertools::{izip, Itertools};
use tracing::instrument;

use feanor_math::homomorphism::Homomorphism;
use feanor_math::ring::{RingStore, El};
use feanor_math::field::Field;
use feanor_math::rings::finite::FiniteRing;

use crate::multilinear::{
    MultilinearBasis, MultilinearBasisIter, MultilinearWeight,
    evaluate_at_fromevals,
    sumcheck::{
        SumcheckBase, Sumcheck, ProductSumcheck, SumcheckMessage, extrapolate_linear
    }
};


// type alias
pub type BSCF<T> = <<T as Sumcheck<2, 1>>::SCB as SumcheckBase<2>>::F;

pub trait BaseFoldSumcheck<'a>: Sumcheck<2, 1>
{
    fn new(field: &'a BSCF<Self>, evalsref: &'a [El<BSCF<Self>>], z: Vec<El<BSCF<Self>>>) -> Self;

    fn compute_round_bsc(&self, challs: &[El<BSCF<Self>>], sum: Option<El<BSCF<Self>>>)
        -> SumcheckMessage<BSCF<Self>,1>;

    // p(., challs) after the rounds that drew challs. Where the workspace holds p(., challs[1..]),
    // this folds it once with challs[0] instead of passing over all evaluations of p
    fn fold_last(&self, challs: &[El<BSCF<Self>>]) -> Vec<El<BSCF<Self>>>;
}


// the prover of the sumcheck sum_x p(x) W(x) of a PCS (BaseFold or WHIR), for W = sum_j c_j w_j:
// the double-efficient BaseFold sumcheck SC if W = eq_z, which factorises variable by variable,
// and otherwise the product sumcheck over the table of W
pub enum WeightedSumcheck<'a, SC: BaseFoldSumcheck<'a>> {
    Eq { sc: SC, z: Vec<El<BSCF<SC>>> },
    Table(ProductSumcheck<'a, BSCF<SC>>)
}

impl<'a, SC: BaseFoldSumcheck<'a>> WeightedSumcheck<'a, SC> {

    // the prover for the evaluations of p and the weights w_j with their coefficients c_j
    #[instrument(skip_all)]
    pub fn new(field: &'a BSCF<SC>, evals: &'a [El<BSCF<SC>>],
        weights: &[(&dyn MultilinearWeight<BSCF<SC>>, El<BSCF<SC>>)]) -> Self
    {
        if let [(w, c)] = weights && field.is_one(c) && let Some(z) = w.as_eq() {
            let z = z.iter().map(|el| field.clone_el(el)).collect_vec();
            let sc = SC::new(field, evals, z.iter().map(|el| field.clone_el(el)).collect());
            return Self::Eq { sc, z };
        }
        let (first, rest) = weights.split_first().expect("no weights to combine");
        let mut table = first.0.evals(&first.1);
        rest.iter().for_each(|(w, c)| table.iter_mut().zip(w.evals(c)).for_each(|(ti, wi)|
            field.add_assign(ti, wi)));
        Self::Table(ProductSumcheck::new(field, evals, table))
    }

    pub fn compute_round(&self, challs: &[El<BSCF<SC>>], sum: Option<El<BSCF<SC>>>)
        -> SumcheckMessage<BSCF<SC>, 1>
    {
        match self {
            Self::Eq { sc, .. } => sc.compute_round_bsc(challs, sum),
            Self::Table(psc) => psc.compute_round(challs, sum)
        }
    }

    // p(., challs) and W(., challs) after challs.len() rounds
    pub fn fold_last(&self, challs: &[El<BSCF<SC>>]) -> [Vec<El<BSCF<SC>>>; 2] {
        match self {
            Self::Eq { sc, z } => [sc.fold_last(challs),
                MultilinearBasis::new(sc.get_base().field(), z).evaluate_partial(challs)],
            Self::Table(psc) => psc.fold_last(challs)
        }
    }
}


// The eq_z scalars of the BaseFold sumcheck sum_x p(x) * eq_z(x). Independent of how (or whether)
// the evaluations of p are stored, so that other provers of this sumcheck (e.g. on encrypted p)
// can reuse it.
pub struct BaseFoldSumcheckBase<'a, R>
    where R: RingStore
{
    field: &'a R,
    z: Vec<El<R>>
}

impl<'a, F> BaseFoldSumcheckBase<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    pub fn new(field: &'a F, z: Vec<El<F>>) -> Self {
        Self { field, z }
    }

    pub fn z(&self) -> &[El<F>] {
        &self.z
    }
}

impl<'a, F> SumcheckBase<2> for BaseFoldSumcheckBase<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    type F = F;

    fn field(&self) -> &F {
        self.field
    }

    fn varcount(&self) -> usize {
        self.z.len()
    }

    fn get_challenge(&self) -> El<F> {
        // the challenges are drawn by the PCS, so not needed
        unimplemented!()
    }

    // the PCS absorbs the messages, as it draws the challenges
    fn absorb(&self, _data: &[u8]) {}

    fn get_other_eval_points(&self) -> [i32; 1] {
        [-1]
    }

    // eq_z, whose scalars are streamed without a table (MultilinearBasis::scalar_pairs), as the
    // double-efficient prover needs
    fn get_weight(&self) -> Option<Box<dyn MultilinearWeight<F> + '_>> {
        Some(Box::new(MultilinearBasis::new(self.field, &self.z)))
    }
}


pub struct BaseFoldSumcheckBasic<'a, R, const TE: bool>
    where R: RingStore
{
    scalars: BaseFoldSumcheckBase<'a, R>,
    evalsref: &'a [El<R>],
    ws: RefCell<Vec<El<R>>>,
}

impl<'a, F, const TE: bool> BaseFoldSumcheck<'a> for BaseFoldSumcheckBasic<'a, F, TE>
    where F: RingStore<Type: Field + FiniteRing>
{
    #[instrument(skip_all)]
    fn new(field: &'a F, evalsref: &'a [El<F>], z: Vec<El<F>>) -> Self
    {
        assert!(1 << z.len() == evalsref.len());
        Self {
            scalars: BaseFoldSumcheckBase::new(field, z),
            evalsref,
            ws: RefCell::default(),
        }
    }

    #[instrument(skip_all)]
    fn compute_round_bsc(&self, challs: &[El<F>], sum: Option<El<F>>) -> SumcheckMessage<F,1> {
        self.compute_round(challs, sum)
    }

    // the workspace is folded from the second round on, and not at all without TE
    fn fold_last(&self, challs: &[El<F>]) -> Vec<El<F>> {
        let field = self.scalars.field();
        let vc = self.scalars.varcount();
        let k = challs.len();
        if TE && k >= 1 {
            self.fold_workspaces(challs, vc - k + 1);
            self.ws.take()
        } else {
            evaluate_at_fromevals(field, vc, challs, self.evalsref)
        }
    }
}


impl<'a, F, const TE: bool> Sumcheck<2, 1> for BaseFoldSumcheckBasic<'a, F, TE>
    where F: RingStore<Type: Field + FiniteRing>
{
    type SCB = BaseFoldSumcheckBase<'a, F>;

    fn TE() -> bool { TE }

    fn get_base(&self) -> &Self::SCB {
        &self.scalars
    }

    fn get_reference(&self) -> [&[El<F>]; 1] {
        [self.evalsref]
    }

    fn get_workspace(&self) -> [&RefCell<Vec<El<F>>>; 1] {
        [&self.ws]
    }

    fn compute_term(ring: &F, at: [&El<F>; 1], scalar: &El<F>) -> El<F> {
        ring.mul_ref(scalar, &at[0])
    }
}


pub struct BaseFoldSumcheckDoubleEfficient<'a, R>
    where R: RingStore
{
    bscb: BaseFoldSumcheckBasic<'a, R, true>,
    m: usize,
}

impl<'a, F> BaseFoldSumcheck<'a> for BaseFoldSumcheckDoubleEfficient<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    #[instrument(skip_all)]
    fn new(field: &'a F, evalsref: &'a [El<F>], z: Vec<El<F>>) -> Self
    {
        let zclone = z.iter().map(|el| field.clone_el(el)).collect_vec();
        let bscb = BaseFoldSumcheckBasic::<'a, F, true>::new(field, evalsref, zclone);
        let vc = z.len();
        let m = vc.div_ceil(2);
        {
            let mut ws = bscb.ws.borrow_mut();
            ws.reserve(1 << m);
            let vcminm = vc - m;

            let eq = MultilinearBasisIter::new(field, &z[..vcminm]);
            bscb.get_reference()[0].chunks_exact(1 << vcminm).for_each(|chunki| ws.push(
                chunki.iter().zip(eq.clone()).fold(field.zero(), |acc, (evalj, eqj)|
                    field.add(acc, field.mul_ref(&evalj, &eqj)))
            ));
        }
        Self { bscb, m }
    }

    #[instrument(skip_all)]
    fn compute_round_bsc(&self, challs: &[El<F>], sum: Option<El<F>>) -> SumcheckMessage<F,1> {
        let i = challs.len();
        let field = self.bscb.scalars.field();
        let vc = self.bscb.scalars.varcount();
        let z = self.bscb.scalars.z();

        if i >= self.m {
            if i == self.m {
                let mut ws = self.bscb.ws.borrow_mut();
                *ws = evaluate_at_fromevals(field, vc, &challs[1..], self.bscb.get_reference()[0]);
            }
            return self.compute_round(challs, sum)
        }

        let mut hzero = field.zero();
        let mut hone = field.zero();
        let otherpoint = self.get_base().get_other_eval_points()[0];
        let other = field.int_hom().map(otherpoint);
        let mut hother = field.zero();

        let eq1 = MultilinearBasisIter::new(field, &z[(vc - self.m)..(vc - i - 1)]);
        let eq2 = MultilinearBasisIter::new(field, challs);

        self.bscb.ws.borrow().chunks_exact(1<<(self.m-i)).zip(eq2).for_each(|(wschunkj, eqj)| {

            let (wsz, wso) = wschunkj.split_at(1 << (self.m - i - 1));

            let mut tmpz = field.zero();
            let mut tmpo = field.zero();
            let mut tmpother = field.zero();

            izip!(wsz, wso, eq1.clone()).for_each(|(wszk, wsok, eqk)| {
                field.add_assign(&mut tmpz, field.mul_ref(&wszk, &eqk));
                
                if sum.is_none() {
                    field.add_assign(&mut tmpo, field.mul_ref(&wsok, &eqk));
                }

                field.add_assign(&mut tmpother, field.mul_ref_fst(&eqk,
                    extrapolate_linear(field, wszk, wsok, otherpoint)))
            });

            field.add_assign(&mut hzero, field.mul_ref(&tmpz, &eqj));
            if sum.is_none() { field.add_assign(&mut hone, field.mul_ref(&tmpo, &eqj)) };
            field.add_assign(&mut hother, field.mul_ref(&tmpother, &eqj));
        });

        let scalar = MultilinearBasis::new(field, &z[(vc - i)..]).evaluate(challs);
        field.mul_assign(&mut hzero,
            field.mul_ref_fst(&scalar, field.sub_ref_snd(field.one(), &z[vc - i - 1])));
        if sum.is_none() {
            field.mul_assign(&mut hone, field.mul_ref(&scalar, &z[vc - i - 1]));
        }
        field.mul_assign(&mut hother, field.mul_ref_fst(&scalar,
            MultilinearBasis::new(field, &z[(vc - i - 1)..(vc - i)]).evaluate(&[other])));

        hone = if let Some(sum) = sum { field.sub_ref_snd(sum, &hzero) } else { hone };
        SumcheckMessage::new([hzero, hone], [otherpoint], [hother])
    }

    // from round m on, the workspace holds p(., challs[1..]) as in the time-efficient prover, and
    // before it the table M of the first pass; the else branch is reached whenever fewer than m + 1
    // rounds run (e.g. WHIR iteration 0 with ks[0] <= m, or BaseFold with large k0)
    fn fold_last(&self, challs: &[El<F>]) -> Vec<El<F>> {
        if challs.len() > self.m {
            self.bscb.fold_last(challs)
        } else {
            let field = self.bscb.scalars.field();
            evaluate_at_fromevals(field, self.bscb.scalars.varcount(), challs, self.bscb.evalsref)
        }
    }
}

impl<'a, F> Sumcheck<2, 1> for BaseFoldSumcheckDoubleEfficient<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    type SCB = BaseFoldSumcheckBase<'a, F>;

    fn TE() -> bool { true }

    fn get_base(&self) -> &Self::SCB {
        self.bscb.get_base()
    }

    fn get_reference(&self) -> [&[El<F>]; 1] {
        // should not be called
        unimplemented!()
    }

    fn get_workspace(&self) -> [&RefCell<Vec<El<F>>>; 1] {
        self.bscb.get_workspace()
    }

    fn compute_term(ring: &F, at: [&El<F>; 1], scalar: &El<F>) -> El<F> {
        BaseFoldSumcheckBasic::<'a, F, true>::compute_term(ring, at, scalar)
    }
}
