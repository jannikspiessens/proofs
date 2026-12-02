use std::cell::{Ref, RefCell};
use itertools::Itertools;
use tracing::instrument;

use feanor_math::ring::{El, RingBase, RingStore, RingExtension};
use feanor_math::rings::finite::FiniteRing;
use feanor_math::serialization::SerializableElementRing;
use feanor_math::field::{Field, FieldStore};
use feanor_math::homomorphism::Homomorphism;
use feanor_math::rings::multivariate::{
    MultivariatePolyRingStore,
    multivariate_impl::MultivariatePolyRingImpl
};

use crate::util::fiatshamir::{Transcript, ring_els_to_bytes};
use crate::multilinear::{
    MultilinearWeight,
    sum_over_hypercube, evaluate_at_fromevals_inplace,
    MultilinearBasisIter, evaluate_at_fromevals
};


// M is the number additional evaluation points besides (0, 1)
pub struct PolyEvals<F: RingStore<Type: Field>, const M: usize>
{
    eval01: [El<F>; 2],
    points: [i32; M],
    evals: [El<F>; M],
}

impl<'a, F: RingStore<Type: Field>, const M: usize> PolyEvals<F, M>
{
    pub fn new(eval01: [El<F>; 2], points: [i32; M], evals: [El<F>; M]) -> Self
    {
        Self { eval01, points, evals }
    }

    fn degone_at_negone(field: &F, atzero: &El<F>, atone: &El<F>) -> El<F> {
        field.sub_ref_snd(field.get_ring().mul_int_ref(atzero, 2), atone)
    }
    
    fn at_zero(&self) -> &El<F> {
        &self.eval01[0]
    }

    // all evaluations, at 0, 1 and the other points, i.e. the message of the prover
    pub fn values(&self) -> impl Iterator<Item = &El<F>> {
        self.eval01.iter().chain(self.evals.iter())
    }

    fn at_one(&self) -> &El<F> {
        &self.eval01[1]
    }

    pub fn at(&self, field: &F, int: i32) -> El<F> {
        match int {
            0 | 1 => field.clone_el(&self.eval01[int as usize]),
            _ => {
                if let Some(eval) = self.points.iter().enumerate().find_map(|(i, p)|
                    (*p == int).then_some(&self.evals[i]))
                { field.clone_el(eval) } else { self.interp(field, &field.int_hom().map(int)) }
            }
        }
    }

    #[instrument(skip_all)]
    pub fn degone_at(&self, field: &F, int: i32) -> El<F> {
        debug_assert!(M == 0);
        match int {
            -1 => PolyEvals::<F, M>::degone_at_negone(field, self.at_zero(), self.at_one()),
            2 => PolyEvals::<F, M>::degone_at_negone(field, self.at_one(), self.at_zero()),
            _ => self.at(field, int)
        }
    }

    pub fn get_points(&self) -> impl Iterator<Item = &i32> {
        [0, 1].iter().chain(self.points.iter())
    }

    pub fn get_evals(&self) -> impl Iterator<Item = &El<F>> {
        self.eval01.iter().chain(self.evals.iter())
    }

    pub fn get_lagrange_polys_at(field: &F, a: &El<F>, points: &[&i32])
        -> impl Iterator<Item = El<F>>
    {
        let inthom = field.int_hom();
        (0..(M+2)).map(move |i| {
            let (nom, invdenom) = points.iter().enumerate().fold(
                (field.one(), 1),
                |(nomacc, invdenomacc), (j, p)| if j != i {(
                    field.mul(nomacc, field.sub_ref_fst(a, inthom.map_ref(p))),
                    invdenomacc * (points[i] - *p)
                )} else { (nomacc, invdenomacc) }
            );
            field.div(&nom, &inthom.map(invdenom))
        })
    }

    pub fn interp(&self, field: &F, a: &El<F>) -> El<F> {
        let points = self.get_points().collect_vec();
        // TODO: this is collecting every iteration of sumcheck
        let lagr = PolyEvals::<F, M>::get_lagrange_polys_at(field, a, &points);
        self.get_evals().zip(lagr).fold(field.zero(), |acc, (e, l)|
            field.add(acc, field.mul_ref_fst(e, l))
        )
    }

    pub fn print(&self, field: &F) {
        self.get_evals().for_each(|eval| field.println(eval))
    }

    pub fn clone(&self, field: &F) -> Self {
        PolyEvals::new(
            core::array::from_fn(|i| field.clone_el(&self.eval01[i])),
            self.points.clone(),
            core::array::from_fn(|i| field.clone_el(&self.evals[i]))
        )
    }

    pub fn eq(&self, field: &F, other: &Self) -> bool {
        (0..M as i32).all(|x| field.eq_el(&self.at(field, x), &other.at(field, x)))
    }
}


// D: degree of the product sumcheck
pub trait SumcheckBase<const D: usize>
{
    type F: RingStore<Type: Field + FiniteRing>;

    fn field(&self) -> &Self::F;
    fn varcount(&self) -> usize;
    fn get_challenge(&self) -> El<Self::F>;
    fn get_other_eval_points(&self) -> [i32; D - 1];

    // absorbs the raw data of a message of the prover (a round polynomial or the final claims,
    // see ring_els_to_bytes) into the transcript from which get_challenge draws, before the
    // challenges that depend on it (see Transcript). There is no default, so that every base
    // decides where its messages go, e.g. nowhere if the caller draws the challenges and absorbs
    // the messages itself (as a PCS)
    fn absorb(&self, data: &[u8]);

    // the multilinear weight w of the sumcheck, whose values are the scalars of
    // Sumcheck::compute_term (see scalar_pairs), or None if w = 1. compute_round extrapolates the
    // scalars linearly in the current variable, which is why there is a single weight
    fn get_weight(&self) -> Option<Box<dyn MultilinearWeight<Self::F> + '_>>;
}


// the transcript of the prover: one round polynomial per round, and the final evaluations of the
// workspaces
pub struct SumcheckProof<F: RingStore<Type: Field>, const M: usize> {
    pub msgs: Vec<PolyEvals<F, M>>,
    pub claimed: Vec<El<F>>
}

impl<F: RingStore<Type: Field>, const M: usize> SumcheckProof<F, M> {
    pub fn clone(&self, field: &F) -> Self {
        Self {
            msgs: self.msgs.iter().map(|h| h.clone(field)).collect(),
            claimed: self.claimed.iter().map(|el| field.clone_el(el)).collect()
        }
    }
}


// type alias used below
type SCF<T, const D: usize, const N: usize>
    = <<T as Sumcheck<D,N>>::SCB as SumcheckBase<D>>::F;


// D: degree of the product sumcheck
// N: number of generic multilinear polynomials in the product sumcheck
pub trait Sumcheck<const D: usize, const N: usize>
    where [(); D - 1]: // trick that tells compiler that D - 1 is still valid usize?
{
    type SCB: SumcheckBase<D>;

    fn TE() -> bool;

    fn get_base(&self) -> &Self::SCB;

    fn get_reference(&self) -> [&[El<SCF<Self,D,N>>]; N];

    fn get_workspace(&self) -> [&RefCell<Vec<El<SCF<Self,D,N>>>>; N];

    // folds the workspaces with the latest challenge challs[0], where logsize is the log of their
    // length before folding; after the first challenge the references are folded instead
    fn fold_workspaces(&self, challs: &[El<SCF<Self,D,N>>], logsize: usize) {
        let field = self.get_base().field();
        let first = challs.len() == 1;
        self.get_workspace().iter().enumerate().for_each(|(k, ws)| {
            let mut wsmut = ws.borrow_mut();
            if first {
                let refs = self.get_reference(); // only call this for the first challenge
                *wsmut = evaluate_at_fromevals(field, logsize, &challs[..1], refs[k]);
            } else {
                debug_assert!(wsmut.len() == 1 << logsize);
                evaluate_at_fromevals_inplace(field, logsize, &challs[..1], &mut wsmut);
                wsmut.truncate(1 << (logsize - 1));
            }
        });
    }

    fn compute_term(ring: &SCF<Self,D,N>, at: [&El<SCF<Self,D,N>>; N],
        scalar: &El<SCF<Self,D,N>>) -> El<SCF<Self,D,N>>;

    // the final claim the verifier expects, from the final evaluations ws of the workspaces and
    // the scalars after all rounds, i.e. the value of the weight at the challenges (one without a
    // weight)
    fn final_claim(field: &SCF<Self,D,N>, ws: &[El<SCF<Self,D,N>>], scalars: &[El<SCF<Self,D,N>>])
        -> El<SCF<Self,D,N>>
    {
        Self::compute_term(field, core::array::from_fn(|k| &ws[k]), &scalars[0])
    }

    #[instrument(skip_all)]
    fn compute_round(&self, challs: &[El<SCF<Self,D,N>>],
        sum: Option<El<SCF<Self,D,N>>>) -> PolyEvals<SCF<Self,D,N>, {D - 1}>
    {
        let field = self.get_base().field();
        let i = challs.len();
        let vc = self.get_base().varcount();
        assert!(i < vc);
        let TE = Self::TE();

        if i > 0 && TE {
            self.fold_workspaces(challs, vc - i + 1);
            debug_assert!(self.get_workspace().iter().all(|v| v.borrow().len() == 1 << vc - i));
        }
        if i == 0 {
            debug_assert!(self.get_reference().iter().all(|v| v.len() == 1 << vc));
        }

        let mut hzero = field.zero();
        let mut hone = field.zero();
        let other_points = self.get_base().get_other_eval_points();
        let mut other_evals: [El<SCF<Self,D,N>>; D - 1] = core::array::from_fn(|_| field.zero());

        let ws = self.get_workspace(); 
        let wsrefref: [Ref<'_, _>; N] = core::array::from_fn(|i| ws[i].borrow());
        let wsref: [&[_]; N] = if !TE || i == 0 { self.get_reference() } else {
            core::array::from_fn::<&[_], N, _>(|i| &wsrefref[i])
        };
        
        let evalchalls = |wsind: usize, ind: usize| -> El<SCF<Self,D,N>> {
            let eq = MultilinearBasisIter::new(field, challs);
            (0..(1 << i)).map(|j| &wsref[wsind][ind + j*(1 << (vc - i))]).zip(eq).fold(field.zero(),
                |acc, (wsel, eqel)| field.add(acc, field.mul_ref(wsel, &eqel)))
        };
        let mut tmpz: [_; N] = core::array::from_fn(|_| field.zero());
        let mut tmpo: [_; N] = core::array::from_fn(|_| field.zero());

        let half = 1 << (vc - i - 1);
        // the scalars are the values of the weight, as pairs over the current variable, and are
        // only computed if there is a weight (and one otherwise)
        let one = field.one();
        let weight = self.get_base().get_weight();
        let mut pairs = weight.as_ref().map(|w| w.scalar_pairs(challs));
        (0..half).for_each(|j| {
            let sci = pairs.as_mut().map(|it| {
                let (sczi, scoi) = it.next().unwrap();
                PolyEvals::<_, 0>::new([sczi, scoi], [], [])
            });
            let (sczi, scoi) = sci.as_ref().map_or((&one, &one), |sc| (sc.at_zero(), sc.at_one()));

            if !TE {
                (0..N).for_each(|k| tmpz[k] = evalchalls(k, j)) ;
            }
            field.add_assign(&mut hzero, Self::compute_term(field,
                core::array::from_fn(|k| if TE { &wsref[k][j] } else { &tmpz[k] }), sczi));

            if !TE { (0..N).for_each(|k| tmpo[k] = evalchalls(k, j+half)); }
            if sum.is_none() {
                field.add_assign(&mut hone, Self::compute_term(field,
                    core::array::from_fn(|k| if TE { &wsref[k][j+half] } else { &tmpo[k] }), scoi));
            }

            // NOTE: initializing the PolyEvals objects here is slower since blocks inlining?
            other_evals.iter_mut().zip(other_points.iter()).for_each(|(eval, point)| {
                let wspi: [_; N] = core::array::from_fn(|k| PolyEvals::new(
                        if TE { core::array::from_fn(|l| field.clone_el(&wsref[k][j+l*half])) }
                        else { [ field.clone_el(&tmpz[k]), field.clone_el(&tmpo[k]) ] },
                    [], []).degone_at(field, *point)
                );
                debug_assert!(wspi.len() == N);
                let scp = sci.as_ref().map(|sc| sc.degone_at(field, *point));
                field.add_assign(eval, Self::compute_term(field,
                    core::array::from_fn(|k| &wspi[k]), scp.as_ref().unwrap_or(&one)
                ))
            });
        });

        hone = if let Some(sum) = sum { field.sub_ref_snd(sum, &hzero) } else { hone };
        PolyEvals::new([hzero, hone], other_points, other_evals)
    }

    // the prover: runs all rounds, drawing the challenges from the base, and returns these with
    // its transcript; consumes the workspaces
    #[instrument(skip_all)]
    fn prove(&self, sum: Option<El<SCF<Self,D,N>>>)
        -> (Vec<El<SCF<Self,D,N>>>, SumcheckProof<SCF<Self,D,N>, {D - 1}>)
        where <SCF<Self,D,N> as RingStore>::Type: SerializableElementRing
    {
        let field = self.get_base().field();

        let rounds = self.get_base().varcount();
        let mut challvec = Vec::with_capacity(rounds);
        let mut msgs = Vec::with_capacity(rounds);
        let mut tmpsum = sum;
        for i in 0..rounds {
            let hdi = self.compute_round(&challvec, tmpsum.take());
            self.get_base().absorb(&ring_els_to_bytes(field, hdi.values()));
            let chall = self.get_base().get_challenge();
            // the claim of the next round, with which it saves one evaluation
            if i + 1 < rounds { tmpsum = Some(hdi.interp(field, &chall)) };

            msgs.push(hdi);
            challvec.insert(0, chall);
        }

        // the final evaluations
        let claimed: Vec<_> = if Self::TE() {
            self.fold_workspaces(&challvec, 1);
            self.get_workspace().into_iter().map(|wsi| wsi.take().swap_remove(0)).collect()
        } else {
            self.get_reference().into_iter().map(|refi|
                evaluate_at_fromevals(field, rounds, &challvec, refi).pop().unwrap()).collect()
        };
        self.get_base().absorb(&ring_els_to_bytes(field, claimed.iter()));

        (challvec, SumcheckProof { msgs, claimed })
    }

    // the verifier: checks the transcript of the prover against the claimed sum, drawing the same
    // challenges from base as the prover, and returns these with the final evaluations of the
    // workspaces, or None if it rejects. It is an associated function so that the verifier only
    // needs base, not the prover's workspaces
    #[instrument(skip_all)]
    fn verify(base: &Self::SCB, sum: El<SCF<Self,D,N>>,
        proof: &SumcheckProof<SCF<Self,D,N>, {D - 1}>)
        -> Option<(Vec<El<SCF<Self,D,N>>>, Vec<El<SCF<Self,D,N>>>)>
        where <SCF<Self,D,N> as RingStore>::Type: SerializableElementRing
    {
        let field = base.field();

        let rounds = base.varcount();
        if proof.msgs.len() != rounds || proof.claimed.len() != N { return None };
        let mut challvec = Vec::with_capacity(rounds);
        // the claim of the current round, of which the first one is the claimed sum
        let mut claim = sum;
        for msg in &proof.msgs {
            base.absorb(&ring_els_to_bytes(field, msg.values()));
            if !field.eq_el(&field.add(msg.at(field, 0), msg.at(field, 1)), &claim) { return None };
            let chall = base.get_challenge();
            claim = msg.interp(field, &chall);
            challvec.insert(0, chall);
        }

        base.absorb(&ring_els_to_bytes(field, proof.claimed.iter()));

        // the value of the weight at the challenges, or one without a weight
        let scalars = base.get_weight().map_or_else(|| vec![field.one()],
            |w| w.evaluate_partial(&challvec));
        let rhs = Self::final_claim(field, &proof.claimed, &scalars);
        field.eq_el(&claim, &rhs).then(|| (challvec,
            proof.claimed.iter().map(|el| field.clone_el(el)).collect()))
    }
}


// the base of a product sumcheck sum_x g(x) w(x) of two tables, which has no weight, with the
// transcript of the run if the sumcheck draws its challenges and absorbs its messages itself (as
// Sumcheck::prove and verify do), and without one if the caller does (e.g. a PCS)
pub struct ProductSumcheckBase<'a, F>
    where F: RingStore
{
    field: &'a F,
    varcount: usize,
    fs: Option<Transcript>
}

impl<'a, F> ProductSumcheckBase<'a, F>
    where F: RingStore
{
    // with the transcript fs of the run, or without one if the caller draws the challenges and
    // absorbs the messages
    pub fn new(field: &'a F, varcount: usize, fs: Option<&Transcript>) -> Self {
        Self { field, varcount, fs: fs.cloned() }
    }
}

impl<'a, F> SumcheckBase<2> for ProductSumcheckBase<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    type F = F;

    fn field(&self) -> &F {
        self.field
    }

    fn varcount(&self) -> usize {
        self.varcount
    }

    fn get_challenge(&self) -> El<F> {
        self.fs.as_ref().expect("the challenges of this sumcheck are drawn by the caller")
            .challenge(self.field)
    }

    // without a transcript, the caller absorbs the messages
    fn absorb(&self, data: &[u8]) {
        if let Some(fs) = &self.fs { fs.absorb(data) }
    }

    fn get_other_eval_points(&self) -> [i32; 1] {
        [-1]
    }

    fn get_weight(&self) -> Option<Box<dyn MultilinearWeight<F> + '_>> {
        None
    }
}


// time-efficient prover of the product sumcheck sum_x g(x) w(x). The table g is the input of the
// caller (e.g. the evaluations of the committed polynomial), which outlives the sumcheck and is
// too large to copy, so it is borrowed. The table w is built together with the sumcheck (e.g. the
// combined weight table of a PCS, built in WeightedSumcheck::new or once per iteration of WHIR),
// so it is owned, since nothing outside the sumcheck would keep it alive for 'a
pub struct ProductSumcheck<'a, F>
    where F: RingStore
{
    scalars: ProductSumcheckBase<'a, F>,
    g: &'a [El<F>],
    w: Vec<El<F>>,
    ws: [RefCell<Vec<El<F>>>; 2]
}

impl<'a, F> ProductSumcheck<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    // with a base without a challenge generator, for callers that draw the challenges
    pub fn new(field: &'a F, g: &'a [El<F>], w: Vec<El<F>>) -> Self {
        Self::from_base(ProductSumcheckBase::new(field, g.len().ilog2() as usize, None), g, w)
    }

    // with the given base, e.g. one whose challenge generator Sumcheck::prove and verify draw from
    pub fn from_base(base: ProductSumcheckBase<'a, F>, g: &'a [El<F>], w: Vec<El<F>>) -> Self {
        assert!(g.len() == w.len() && g.len() == 1 << base.varcount && g.len() > 1);
        Self {
            scalars: base,
            g,
            w,
            ws: Default::default()
        }
    }

    // g(., challs) and w(., challs) after challs.len() rounds: the workspaces still lack the fold
    // with the latest challenge, or are empty after a single round
    pub fn fold_last(&self, challs: &[El<F>]) -> [Vec<El<F>>; 2] {
        let field = self.scalars.field;
        let vc = self.scalars.varcount;
        let i = challs.len();
        let refs = self.get_reference();
        core::array::from_fn(|k| if i == 1 {
            evaluate_at_fromevals(field, vc, &challs[..1], refs[k])
        } else {
            evaluate_at_fromevals(field, vc - i + 1, &challs[..1], &self.ws[k].borrow())
        })
    }
}

impl<'a, F> Sumcheck<2, 2> for ProductSumcheck<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    type SCB = ProductSumcheckBase<'a, F>;

    fn TE() -> bool { true }

    fn get_base(&self) -> &Self::SCB {
        &self.scalars
    }

    fn get_reference(&self) -> [&[El<F>]; 2] {
        [self.g, &self.w]
    }

    fn get_workspace(&self) -> [&RefCell<Vec<El<F>>>; 2] {
        [&self.ws[0], &self.ws[1]]
    }

    fn compute_term(ring: &F, at: [&El<F>; 2], _scalar: &El<F>) -> El<F> {
        // the scalars are all one
        ring.mul_ref(at[0], at[1])
    }
}


pub fn sumcheck_sum<F, const M: usize>(mpolyring: &MultivariatePolyRingImpl<F>,
    poly: &El<MultivariatePolyRingImpl<F>>, freevarind: usize, otherevalpoints: [i32; M])
    -> PolyEvals<F,M>
    where F: FieldStore<Type: Field>
{
    assert!(mpolyring.appearing_indeterminates(poly).into_iter().all(|(varind, _)| varind <= freevarind));
    let maxdeg =  mpolyring.appearing_indeterminates(poly).into_iter().map(|(_, exp)| exp).max().unwrap();
    assert!(maxdeg == M + 1);
    assert!(maxdeg <= 2);
    let field = mpolyring.get_ring().base_ring();
    let sufflen = mpolyring.indeterminate_count() - freevarind;

    let makesuffix = |at: El<F>| {
        let mut suffix = vec![at];
        suffix.extend((0..(sufflen-1)).map(|_| field.zero()));
        suffix
    };

    let c0 = sum_over_hypercube(mpolyring, poly, freevarind, &makesuffix(field.zero()));
    let c1 = sum_over_hypercube(mpolyring, poly, freevarind, &makesuffix(field.one()));

    PolyEvals::new([c0, c1], otherevalpoints, core::array::from_fn(|i|
        sum_over_hypercube(mpolyring, poly, freevarind,
            &makesuffix(field.int_hom().map_ref(&otherevalpoints[i])))
    ))
}


#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::seq::VectorFn;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::rings::zn::zn_64::Zn;
    use feanor_math::assert_el_eq;
    use feanor_math::rings::finite::FiniteRingStore;

    use crate::util::gen_random;
    use crate::multilinear::{
        MultilinearBasis,
        sum_over_hypercube,
        from_hypercube_coeffs,
        sum_over_hypercube_fromcoeff,
        sum_over_hypercube_withscalars,
        evalscalars_to_coeffscalars
    };

    #[test]
    fn test_sumoverhypercube() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let polyring = MultivariatePolyRingImpl::new(field.clone(), N);

        let zinner = gen_random(&field, &mut rng, N);
        let z = (0..N).map_fn(|i| field.clone_el(&zinner[i]));
        let zvec: Vec<_> = z.clone().into_iter().collect();

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let poly = from_hypercube_coeffs(&polyring, &randomcoeffs);

        let poly0 = polyring.specialize(&poly, N - 1, &polyring.create_term(field.zero(), polyring.create_monomial((0..N).map(|_| 0))));
        assert_el_eq!(field,
            sum_over_hypercube(&polyring, &poly0, N, &[]),
            sum_over_hypercube_fromcoeff(&field, 1 << N, randomcoeffs.iter().take(1 << (N - 1)).map(|c| field.clone_el(&c))));

        let poly1 = polyring.specialize(&poly, N - 1, &polyring.create_term(field.one(), polyring.create_monomial((0..N).map(|_| 0))));

        let poly10 = polyring.sub(poly1, poly0);
        assert_el_eq!(field,
            sum_over_hypercube(&polyring, &poly10, N, &[]),
            sum_over_hypercube_fromcoeff(&field, 1 << N, randomcoeffs.iter().skip(1 << (N - 1)).map(|c| field.clone_el(&c)))
            );

        assert_el_eq!(field,
            sum_over_hypercube(&polyring, &poly, N, &[]),
            sum_over_hypercube_fromcoeff(&field, 1 << N, randomcoeffs.iter().map(|c| field.clone_el(&c)))
        );

        let polyscalar = polyring.mul_ref_fst(&poly, polyring.one());
        let mut scalars = (0..(1 << N)).map(|_| field.one()).collect::<Vec<_>>();
        evalscalars_to_coeffscalars(&field, N, &mut scalars);
        assert_el_eq!(field,
            sum_over_hypercube(&polyring, &polyscalar, N, &[]),
            sum_over_hypercube_withscalars(&field, scalars.iter(), randomcoeffs.iter())
        );

        let eq = MultilinearBasis::new(&field, &zvec).polynomial(&polyring);
        let y = polyring.evaluate(&poly, &z, field.identity());
        let scpoly = polyring.mul_ref_fst(&poly, eq);

        assert_el_eq!(field, sum_over_hypercube(&polyring, &scpoly, N, &[]), y);
    }

    #[test]
    fn test_sumchecksum() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let polyring = MultivariatePolyRingImpl::new(field.clone(), N);

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let mut poly = from_hypercube_coeffs(&polyring, &randomcoeffs);
        
        // to make poly have variables of deg 2
        let zinner = gen_random(&field, &mut rng, N);
        let z = (0..N).map_fn(|i| field.clone_el(&zinner[i]));
        let zvec: Vec<_> = z.clone().into_iter().collect();
        let eq = MultilinearBasis::new(&field, &zvec).polynomial(&polyring);
        poly = polyring.mul_ref_fst(&poly, eq);
        
        let sum = sum_over_hypercube(&polyring, &poly, N, &[]);

        let mut hd = sumcheck_sum(&polyring, &poly, N - 1, [2]);

        assert_el_eq!(field, &field.add(hd.at(&field, 0), hd.at(&field, 1)), &sum);

        for ind in 1..=N-1 {
            //println!("tested: {}", ind - 1);
            let r = field.random_element(rand::random::<u64>);
            poly = polyring.specialize(&poly, N - ind,
                &polyring.create_term(field.clone_el(&r), polyring.create_monomial((0..N).map(|_| 0))));
            let sum = hd.interp(&field, &r);
            hd = sumcheck_sum(&polyring, &poly, N - ind - 1, [2]);
            assert_el_eq!(field, &field.add(hd.at(&field, 0), hd.at(&field, 1)), &sum);
        }
    }
}
