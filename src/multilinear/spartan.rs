use itertools::{izip, Itertools};
use std::cell::RefCell;
use rand::Rng;
use tracing::instrument;

use feanor_math::integer::IntegerRingStore;
use feanor_math::field::Field;
use feanor_math::ring::{RingStore, El};
use feanor_math::rings::finite::FiniteRing;

use crate::{
    codes::foldablecodes::RSFoldableCode,
    commit::{
        MultilinearPCS,
        basefold::{
            BaseFoldPCS,
            BaseFoldSumcheck
        },
    },
    r1cs::R1CS,
    util::{gen_random, Coeff, CoeffRing, ZZbig},
    multilinear::{
        sumcheck::{Sumcheck, SumcheckBase, SumcheckProof, ProductSumcheckBase},
        MultilinearBasis, MultilinearWeight,
        evals_to_coeffs_inplace, evaluate_at_fromevals
    }
};

pub struct SpartanPIOP<'a, PCS: MultilinearPCS<'a>>
{
    vc_rows: usize,
    vc_cols: usize,
    r1cs: R1CS<'a, CoeffRing<PCS::Poly>>,
    z: Vec<Coeff<PCS::Poly>>, // TODO: can also be &'a reference
    zA: Vec<Coeff<PCS::Poly>>,
    zB: Vec<Coeff<PCS::Poly>>,
    zC: Vec<Coeff<PCS::Poly>>,
    pcs: PCS,
    zcoeff: Option<Vec<Coeff<PCS::Poly>>>,
    com: Option<PCS::C>
}

// the transcripts of the rowcheck and the lincheck, and the opening of z at the point the lincheck
// ends in
pub struct SpartanProof<'a, PCS: MultilinearPCS<'a>>
    where CoeffRing<PCS::Poly>: RingStore<Type: Field>
{
    pub rowcheck: SumcheckProof<CoeffRing<PCS::Poly>, 2>,
    pub lincheck: SumcheckProof<CoeffRing<PCS::Poly>, 1>,
    pub opening: PCS::P
}

impl<'a, F, BSC> SpartanPIOP<'a, BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
    where F: RingStore + Clone, F::Type: Field + FiniteRing,
          BSC: BaseFoldSumcheck<'a>, <BSC as Sumcheck<2,1>>::SCB: SumcheckBase<2, F = F>
{
    pub fn new_extra(field: &'a F, z: Vec<El<F>>, r1cs: R1CS<'a, F>,
        zA: Vec<El<F>>, zB: Vec<El<F>>, zC: Vec<El<F>>, ver_rep: Option<usize>) -> Self
    {
        assert!(z.len().is_power_of_two());
        let vc_cols = z.len().ilog2() as usize;

        // TODO: set reasonable parameters here
        let k0 = 1;
        let c = 8;

        let pcs = BaseFoldPCS::<'a, RSFoldableCode<'a, F>, BSC>
            ::new(field, vc_cols, k0, c, ver_rep);

        // NOTE: if none then we do not intend on actually computing the pcs at the end
        let (zcoeff, com) = if ver_rep.is_some() {
            // TODO: avoid clone here?
            let mut zcoeff = z.iter().map(|el| field.clone_el(el)).collect_vec();
            evals_to_coeffs_inplace(field, vc_cols, &mut zcoeff);
            let com = pcs.commit(&zcoeff);
            (Some(zcoeff), Some(com))
        } else {(None, None)};

        let vc_rows = r1cs.A.rowlogsize();

        Self {
            pcs,
            vc_rows,
            vc_cols,
            r1cs,
            z, zA, zB, zC,
            zcoeff,
            com
        }
    }

    pub fn new(ring: &'a F, z: Vec<El<F>>, r1cs: R1CS<'a, F>, ver_rep: usize) -> Self
    {
        let zA = r1cs.A.mul(&z);
        let zB = r1cs.B.mul(&z);
        let zC = r1cs.C.mul(&z);
        SpartanPIOP::new_extra(ring, z, r1cs, zA, zB, zC, Some(ver_rep))
    }

    pub fn proofsize(&'a self) -> usize {
        let rowchecksize = 4*self.vc_rows;
        let linchecksize = 3*self.vc_cols;
        let bits =
            ZZbig.abs_log2_ceil(&self.pcs.coeffring().characteristic(ZZbig).unwrap()).unwrap();
        return self.pcs.proofsize() + bits*(rowchecksize + linchecksize)
    }
}
    
impl<'a, PCS: MultilinearPCS<'a>> SpartanPIOP<'a, PCS>
{
    pub fn field(&self) -> &CoeffRing<PCS::Poly> {
        self.pcs.coeffring()
    }

    pub fn r1cs(&self) -> &R1CS<'a, CoeffRing<PCS::Poly>> {
        &self.r1cs
    }

    pub fn varcount_rows(&self) -> usize {
        self.vc_rows
    }

    pub fn varcount_cols(&self) -> usize {
        self.vc_cols
    }

    // pub fn tau(&self) -> &Vec<Coeff<PCS::Poly>> {
    //     &self.tau
    // }

    pub fn challenge(&mut self) -> Coeff<PCS::Poly> {
        self.pcs.get_challenge()
    }

    pub fn get_zM(&self) -> [&Vec<Coeff<PCS::Poly>>; 4] {
        [&self.z, &self.zA, &self.zB, &self.zC]
    }
}

impl<'a, F, BSC> SpartanPIOP<'a, BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
    where F: RingStore + Clone, F::Type: Field + FiniteRing,
          BSC: BaseFoldSumcheck<'a>, <BSC as Sumcheck<2,1>>::SCB: SumcheckBase<2, F = F>
{
    // resets the Fiat-Shamir state of the PCS, from which all challenges of the PIOP are drawn,
    // so that a verifier can replay the challenges of a prover that started from the same state
    pub fn reset_fs(&self) {
        self.pcs.reset_fs()
    }

    pub fn random<RNG: Rng>(field: &'a F, mut rng: RNG,
        vc: usize, vcrows: usize, ver_rep: usize) -> Self
    {
        let mut z = gen_random(field, &mut rng, 1 << vc);
        while z.iter().all(|zi| field.is_zero(zi)) {
            z = gen_random(field, &mut rng, 1 << vc);
        }
        let (r1cs, zA, zB, zC) = R1CS::random_from(field, rng, &z, 1 << vcrows);
        SpartanPIOP::new_extra(field, z, r1cs, zA, zB, zC, Some(ver_rep))
    }

    // the prover: the rowcheck, which leaves the claims on zA, zB and zC at rX; the lincheck of a
    // random combination of these with rA, rB and rC; and the opening of z at the point rY the
    // lincheck ends in (as BlindSpartanPIOP::prove)
    #[instrument(skip_all)]
    pub fn prove(&'a self) -> SpartanProof<'a, BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>> {
        let field = self.field();

        // the challenges are simulated by the seeded randomness of the PCS, which the verifier
        // resets as well
        self.reset_fs();
        let rowcheck = SpartanRowcheck::for_piop(self);
        let (rX, rowproof) = rowcheck.prove(Some(field.zero()));
        let [rA, rB, rC] = Self::draw_combination(rowcheck.get_base());

        let [vA, vB, vC] = core::array::from_fn(|k| field.clone_el(&rowproof.claimed[k]));
        let linchecksum = SpartanLincheck::<BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
            ::compute_start(field, &rA[0], &rB[0], &rC[0], vA, vB, vC);
        let lincheck = SpartanLincheck::for_piop(self, &rA, &rB, &rC, rX);
        let (rY, linproof) = lincheck.prove(Some(linchecksum));

        // TODO: with a WeightedMultilinearPCS (e.g. WhirPCS), the lincheck and this opening of z
        // collapse into a single weighted_eval of z with the weight M (as a MultilinearBasisEvals of
        // get_zM, or a sparse weight evaluating the R1CS matrices at (r_X, .))
        let y = field.clone_el(&linproof.claimed[1]);
        let opening = self.pcs.eval(self.com.as_ref().unwrap(), rY, y, self.zcoeff.as_deref(),
            Some(&self.z));
        SpartanProof { rowcheck: rowproof, lincheck: linproof, opening }
    }

    // the verifier: replays the challenges of the prover, checks both sumchecks, the claim on M
    // against the R1CS, and the opening of z (as BlindSpartanPIOP::verify)
    #[instrument(skip_all)]
    pub fn verify(&'a self, proof: SpartanProof<'a, BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>)
        -> bool
    {
        let field = self.field();

        self.reset_fs();
        let rowbase = SpartanRowcheckBase::for_piop(self);
        let Some((rX, v)) = SpartanRowcheck::<BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
            ::verify(&rowbase, field.zero(), &proof.rowcheck) else { return false };
        let [rA, rB, rC] = Self::draw_combination(&rowbase);

        let [vA, vB, vC] = v.try_into().ok().unwrap();
        let sum = SpartanLincheck::<BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
            ::compute_start(field, &rA[0], &rB[0], &rC[0], vA, vB, vC);
        let linbase = SpartanLincheck::<BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
            ::base_for_piop(self);
        let Some((rY, w)) = SpartanLincheck::<BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>
            ::verify(&linbase, sum, &proof.lincheck) else { return false };

        // the claim on M is the combination of the matrices at (rX, rY), which the verifier
        // computes from the R1CS
        let M = SpartanLincheck::get_zM(self, &rA, &rB, &rC,
            rX.iter().map(|el| field.clone_el(el)).collect());
        let [wM, wz] = w.try_into().ok().unwrap();
        field.eq_el(&wM, &evaluate_at_fromevals(field, self.varcount_cols(), &rY, &M).pop().unwrap()) &&
            self.pcs.verify(self.com.as_ref().unwrap(), &rY, wz, self.zcoeff.as_deref().unwrap(),
                proof.opening)
    }

    pub fn execute(&'a self) -> bool {
        let proof = self.prove();
        self.verify(proof)
    }

    // the challenges rA, rB and rC of the combination of the claims of the rowcheck
    fn draw_combination(base: &SpartanRowcheckBase<'a, BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>)
        -> [Vec<El<F>>; 3]
    {
        core::array::from_fn(|_| vec![base.get_challenge()])
    }
}

pub struct SpartanRowcheckBase<'a, PCS: MultilinearPCS<'a>> {
    piop: &'a SpartanPIOP<'a, PCS>,
    tau: Vec<Coeff<PCS::Poly>>
}

impl<'a, PCS: MultilinearPCS<'a>> SpartanRowcheckBase<'a, PCS>
{
    pub fn for_piop(piop: &'a SpartanPIOP<'a, PCS>) -> Self {

        let tau = (0..piop.vc_rows).map(|_| piop.pcs.get_challenge()).collect();
        Self { piop, tau }
    }

    pub fn piop(&self) -> &SpartanPIOP<'a, PCS> {
        &self.piop
    }
}

impl<'a, PCS> SumcheckBase<3> for SpartanRowcheckBase<'a, PCS>
    where PCS: MultilinearPCS<'a>, CoeffRing<PCS::Poly>: RingStore<Type: Field + FiniteRing>
{
    type F = CoeffRing<PCS::Poly>;

    fn field(&self) -> &Self::F {
        self.piop.field()
    }

    fn varcount(&self) -> usize {
        self.piop.varcount_rows()
    }

    fn get_challenge(&self) -> El<Self::F> {
        self.piop.pcs.get_challenge()
    }

    fn get_other_eval_points(&self) -> [i32; 2] {
        [-1, 2]
    }

    fn get_weight(&self) -> Option<Box<dyn MultilinearWeight<Self::F> + '_>> {
        Some(Box::new(MultilinearBasis::new(self.piop.field(), &self.tau)))
    }
}

pub struct SpartanRowcheck<'a, PCS: MultilinearPCS<'a>> {
    base: SpartanRowcheckBase<'a, PCS>,
    zA: RefCell<Vec<Coeff<PCS::Poly>>>,
    zB: RefCell<Vec<Coeff<PCS::Poly>>>,
    zC: RefCell<Vec<Coeff<PCS::Poly>>>
}

impl<'a, PCS: MultilinearPCS<'a>> SpartanRowcheck<'a, PCS>
{
    pub fn for_piop(piop: &'a SpartanPIOP<'a, PCS>) -> Self {
        Self {
            base: SpartanRowcheckBase::for_piop(piop),
            zA: RefCell::default(),
            zB: RefCell::default(),
            zC: RefCell::default()
        }
    }

    pub fn base(&self) -> &SpartanRowcheckBase<'a, PCS> {
        &self.base
    }
}

impl<'a, PCS> Sumcheck<3, 3> for SpartanRowcheck<'a, PCS>
    where PCS: MultilinearPCS<'a>, CoeffRing<PCS::Poly>: RingStore<Type: Field + FiniteRing>
{
    type SCB = SpartanRowcheckBase<'a, PCS>;

    fn TE() -> bool { true } // TODO: make generic const?

    fn get_base(&self) -> &Self::SCB {
        &self.base
    }

    fn get_reference(&self) -> [&[Coeff<PCS::Poly>]; 3] {
        [&self.base.piop.zA, &self.base.piop.zB, &self.base.piop.zC]
    }

    fn get_workspace(&self) -> [&RefCell<Vec<Coeff<PCS::Poly>>>; 3] {
        [&self.zA, &self.zB, &self.zC]
    }

    fn compute_term(ring: &CoeffRing<PCS::Poly>, at: [&Coeff<PCS::Poly>; 3], scalar: &Coeff<PCS::Poly>) -> Coeff<PCS::Poly> {
        ring.mul_ref_fst(&scalar, ring.sub_ref_snd(ring.mul_ref(at[0], at[1]), at[2]))
    }
}

pub struct SpartanLincheck<'a, PCS: MultilinearPCS<'a>>
{
    piop: &'a SpartanPIOP<'a, PCS>,
    base: ProductSumcheckBase<'a, CoeffRing<PCS::Poly>>,
    M: Vec<Coeff<PCS::Poly>>,
    wsM: RefCell<Vec<Coeff<PCS::Poly>>>,
    wsz: RefCell<Vec<Coeff<PCS::Poly>>>
}

impl<'a, PCS> SpartanLincheck<'a, PCS>
    where PCS: MultilinearPCS<'a>, CoeffRing<PCS::Poly>: RingStore<Type: Field>
{

    pub fn for_piop(piop: &'a SpartanPIOP<'a, PCS>, rA: &[Coeff<PCS::Poly>], rB: &[Coeff<PCS::Poly>],
        rC: &[Coeff<PCS::Poly>], rX: Vec<Coeff<PCS::Poly>>) -> Self
    {
        // TODO: can we avoid having to store M for duration 'a ?
        let M = SpartanLincheck::get_zM(&piop, rA, rB, rC, rX);
        let base = SpartanLincheck::base_for_piop(piop);
        Self { piop, base, M, wsM: RefCell::default(), wsz: RefCell::default() }
    }

    // the base of the lincheck, the product sumcheck sum_y M(y) z(y) over the column variables,
    // whose challenges are drawn by the PCS
    pub fn base_for_piop(piop: &'a SpartanPIOP<'a, PCS>)
        -> ProductSumcheckBase<'a, CoeffRing<PCS::Poly>>
    {
        ProductSumcheckBase::with_challenges(piop.field(), piop.varcount_cols(),
            move || piop.pcs.get_challenge())
    }

    pub fn get_zM(piop: &SpartanPIOP<'a, PCS>, rA: &[Coeff<PCS::Poly>], rB: &[Coeff<PCS::Poly>],
        rC: &[Coeff<PCS::Poly>], rX: Vec<Coeff<PCS::Poly>>) -> Vec<Coeff<PCS::Poly>>
    {
        debug_assert!(rA.len() == rB.len());
        debug_assert!(rB.len() == rC.len());
        debug_assert!(1 << (piop.vc_rows - rX.len()) == rA.len());
        // TODO: would it be faster to first make a linear combination of the matrices and only
        // then evaluate that matrix at the rowvars?
        let ArX = piop.r1cs.A.evaluate_rowvars(&rX);
        let BrX = piop.r1cs.B.evaluate_rowvars(&rX);
        let CrX = piop.r1cs.C.evaluate_rowvars(&rX);
        let field = piop.field();
        (0..(1 << piop.vc_cols)).map(|j| izip!(ArX.iter(), BrX.iter(), CrX.iter(), rA, rB, rC).fold(
            field.zero(), |acc, (ArXi, BrXi, CrXi, rAi, rBi, rCi)| field.add(acc,
                SpartanLincheck::<PCS>::compute_start(field, rAi, rBi, rCi,
                    field.clone_el(&ArXi[j]), field.clone_el(&BrXi[j]), field.clone_el(&CrXi[j])))
        )).collect()
    }

    pub fn compute_start(ring: &CoeffRing<PCS::Poly>, rA: &Coeff<PCS::Poly>, rB: &Coeff<PCS::Poly>,
        rC: &Coeff<PCS::Poly>, vA: Coeff<PCS::Poly>, vB: Coeff<PCS::Poly>, vC: Coeff<PCS::Poly>)
        -> Coeff<PCS::Poly>
    {
        ring.add(ring.mul_ref_fst(rA, vA),
            ring.add(ring.mul_ref_fst(rB, vB), ring.mul_ref_fst(rC, vC)))
    }
}

impl<'a, PCS> Sumcheck<2, 2> for SpartanLincheck<'a, PCS>
    where PCS: MultilinearPCS<'a>, CoeffRing<PCS::Poly>: RingStore<Type: Field + FiniteRing>
{
    type SCB = ProductSumcheckBase<'a, CoeffRing<PCS::Poly>>;

    fn TE() -> bool { true } // TODO: make generic const?

    fn get_base(&self) -> &Self::SCB {
        &self.base
    }

    fn get_reference(&self) -> [&[Coeff<PCS::Poly>]; 2] {
        [&self.M, &self.piop.z]
    }

    fn get_workspace(&self) -> [&RefCell<Vec<Coeff<PCS::Poly>>>; 2] {
        [&self.wsM, &self.wsz]
    }

    fn compute_term(ring: &CoeffRing<PCS::Poly>, at: [&Coeff<PCS::Poly>; 2], _scalar: &Coeff<PCS::Poly>) -> Coeff<PCS::Poly> {
        ring.mul_ref(at[0], at[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::rings::zn::zn_64::Zn;

    const VREP: usize = 100;

    #[test]
    fn test_spartan() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 14;
        
        let spartan: SpartanPIOP::<'_, BaseFoldPCS<'_, RSFoldableCode<_>,
            crate::commit::basefold::BaseFoldSumcheckDoubleEfficient<_>>>
            // crate::commit::basefold::BaseFoldSumcheckBasic<_, false>>>
            // crate::commit::basefold::BaseFoldSumcheckBasic<_, true>>>
                = SpartanPIOP::random(&field, &mut rng, N, N+1, VREP);

        assert!(spartan.execute());
    }

    // one entry of zC violates the R1CS, which the rowcheck catches; and a tampered final claim of
    // the lincheck is rejected
    #[test]
    fn test_spartan_reject() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 8;

        let z = crate::util::gen_random(&field, &mut rng, 1 << N);
        let (r1cs, zA, zB, mut zC) = R1CS::random_from(&field, &mut rng, &z, 1 << N);
        field.add_assign(&mut zC[0], field.one());
        let spartan: SpartanPIOP::<'_, BaseFoldPCS<'_, RSFoldableCode<_>,
            crate::commit::basefold::BaseFoldSumcheckDoubleEfficient<_>>>
                = SpartanPIOP::new_extra(&field, z, r1cs, zA, zB, zC, Some(VREP));
        assert!(!spartan.execute());

        let spartan: SpartanPIOP::<'_, BaseFoldPCS<'_, RSFoldableCode<_>,
            crate::commit::basefold::BaseFoldSumcheckDoubleEfficient<_>>>
                = SpartanPIOP::random(&field, &mut rng, N, N, VREP);
        let mut proof = spartan.prove();
        field.add_assign(&mut proof.lincheck.claimed[0], field.one());
        assert!(!spartan.verify(proof));
    }
}
