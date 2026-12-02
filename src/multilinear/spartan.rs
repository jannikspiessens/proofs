use itertools::Itertools;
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
        sumcheck::{Sumcheck, SumcheckBase, SumcheckProof, ProductSumcheck, ProductSumcheckBase},
        MultilinearBasis, MultilinearBasisIter, MultilinearWeight,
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

    pub fn challenge(&mut self) -> Coeff<PCS::Poly> {
        self.pcs.get_challenge()
    }

    pub fn get_zM(&self) -> [&Vec<Coeff<PCS::Poly>>; 4] {
        [&self.z, &self.zA, &self.zB, &self.zC]
    }
}

impl<'a, PCS> SpartanPIOP<'a, PCS>
    where PCS: MultilinearPCS<'a>, CoeffRing<PCS::Poly>: RingStore<Type: Field>
{
    // the base of the lincheck, the product sumcheck sum_y z(y) M(y) over the column variables,
    // whose challenges are drawn by the PCS
    pub fn lincheck_base(&'a self) -> ProductSumcheckBase<'a, CoeffRing<PCS::Poly>> {
        ProductSumcheckBase::with_challenges(self.field(), self.vc_cols,
            move || self.pcs.get_challenge())
    }

    // the weight M(y) = sum_s rA(s) A(s, rX, y) + rB(s) B(s, rX, y) + rC(s) C(s, rX, y) of the
    // lincheck, where s ranges over the 2^k values of the k = vc_rows - rX.len() lowest row
    // variables, for the challenges rA, rB, rC (one per s) of the combination of the claims of
    // the rowcheck at (s, rX). For k = 0 (as here) these are single challenges, and k > 0 lets a
    // rowcheck stop k rounds early (as the blind rowcheck, which leaves the log P slot variables)
    pub fn get_M(&self, rA: &[Coeff<PCS::Poly>], rB: &[Coeff<PCS::Poly>], rC: &[Coeff<PCS::Poly>],
        rX: &[Coeff<PCS::Poly>]) -> Vec<Coeff<PCS::Poly>>
    {
        debug_assert!(rX.len() <= self.vc_rows);
        debug_assert!([rA, rB, rC].iter().all(|r| r.len() == 1 << (self.vc_rows - rX.len())));
        // a single pass over the nonzeros of A, B and C, each scaled by the weight r(s) eq(rX, x)
        // of its row (s, x) and added to M, so that neither the combination of the matrices nor
        // their evaluations at rX are stored
        let field = self.field();
        let mut res = (0..(1 << self.vc_cols)).map(|_| field.zero()).collect_vec();
        for (mat, r) in [(&self.r1cs.A, rA), (&self.r1cs.B, rB), (&self.r1cs.C, rC)] {
            // the rows (s, x) are ordered lsb first, i.e. with s varying fastest
            let weights = MultilinearBasisIter::new(field, rX).flat_map(|eqx|
                r.iter().map(move |rs| field.mul_ref(rs, &eqx)));
            mat.matrix().iter_rows().zip(weights).for_each(|(row, w)|
                row.iter().for_each(|(j, el)| field.add_assign(&mut res[*j], field.mul_ref(el, &w))));
        }
        res
    }

    // rA vA + rB vB + rC vC, e.g. the claim of the lincheck from the claims of the rowcheck
    pub fn compute_start(ring: &CoeffRing<PCS::Poly>, rA: &Coeff<PCS::Poly>, rB: &Coeff<PCS::Poly>,
        rC: &Coeff<PCS::Poly>, vA: Coeff<PCS::Poly>, vB: Coeff<PCS::Poly>, vC: Coeff<PCS::Poly>)
        -> Coeff<PCS::Poly>
    {
        ring.add(ring.mul_ref_fst(rA, vA),
            ring.add(ring.mul_ref_fst(rB, vB), ring.mul_ref_fst(rC, vC)))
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
        let [rA, rB, rC] = Self::draw_combination(rowcheck.get_base(), 0);

        let [vA, vB, vC] = core::array::from_fn(|k| field.clone_el(&rowproof.claimed[k]));
        let linchecksum = Self::compute_start(field, &rA[0], &rB[0], &rC[0], vA, vB, vC);
        // the product sumcheck of z, borrowed from the PIOP, and the weight M, owned by it
        let lincheck = ProductSumcheck::from_base(self.lincheck_base(), &self.z,
            self.get_M(&rA, &rB, &rC, &rX));
        let (rY, linproof) = lincheck.prove(Some(linchecksum));

        // NOTE: with a WeightedMultilinearPCS (e.g. WhirPCS), the lincheck and this opening of z
        // collapse into a single weighted_eval of z with the weight M (as a MultilinearBasisEvals of
        // get_M, or a sparse weight evaluating the R1CS matrices at (r_X, .))
        let y = field.clone_el(&linproof.claimed[0]);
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
        let [rA, rB, rC] = Self::draw_combination(&rowbase, 0);

        let [vA, vB, vC] = v.try_into().ok().unwrap();
        let sum = Self::compute_start(field, &rA[0], &rB[0], &rC[0], vA, vB, vC);
        let linbase = self.lincheck_base();
        let Some((rY, w)) = ProductSumcheck::<'a, F>::verify(&linbase, sum, &proof.lincheck)
            else { return false };

        // the claim on M is the combination of the matrices at (rX, rY), which the verifier
        // computes from the R1CS
        let M = self.get_M(&rA, &rB, &rC, &rX);
        let [wz, wM] = w.try_into().ok().unwrap();
        field.eq_el(&wM, &evaluate_at_fromevals(field, self.varcount_cols(), &rY, &M).pop().unwrap()) &&
            self.pcs.verify(self.com.as_ref().unwrap(), &rY, wz, self.zcoeff.as_deref().unwrap(),
                proof.opening)
    }

    pub fn execute(&'a self) -> bool {
        let proof = self.prove();
        self.verify(proof)
    }

    // the challenges rA, rB and rC of the combination of the claims of the rowcheck, 2^k each, one
    // per s in {0,1}^k for a rowcheck that stops k rounds early and leaves the claims at (s, rX)
    // (as in get_M); k = 0 here, and k = log P for the blind rowcheck
    pub fn draw_combination(base: &SpartanRowcheckBase<'a, BaseFoldPCS<'a, RSFoldableCode<'a, F>, BSC>>,
        k: usize) -> [Vec<El<F>>; 3]
    {
        core::array::from_fn(|_| (0..(1 << k)).map(|_| base.get_challenge()).collect_vec())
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
