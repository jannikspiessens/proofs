use std::alloc::Global;
use std::marker::PhantomData;
use itertools::{izip, Itertools};
use tracing::instrument;

use feanor_math::integer::IntegerRingStore;
use feanor_math::ring::{RingStore, RingBase, El};
use feanor_math::field::{Field, FieldStore};
use feanor_math::serialization::SerializableElementRing;
use feanor_math::rings::finite::FiniteRing;
use feanor_math::rings::multivariate::{
    MultivariatePolyRingStore,
    multivariate_impl::MultivariatePolyRingImpl
};

use crate::util::{Coeff, CoeffRing, ZZbig, expected_distinct, avg_merkle_multiproof_bits};
use crate::util::fiatshamir::{Transcript, Root, merkle_root, ring_els_to_bytes};
use crate::codes::{
    LinearCode,
    foldablecodes::FoldableCode
};
use crate::multilinear::{
    MultilinearBasis, MultilinearWeight,
    get_hypercube_coeffs, coeffs_to_evals_inplace, evals_to_coeffs,
    sum_over_hypercube_withscalars,
    combine_weights_partial,
    sumcheck::{
        SumcheckBase, Sumcheck,
        sumcheck_sum, SumcheckMessage
    }
};
use crate::commit::{
    MultilinearPCS, WeightedMultilinearPCS, Proof, Commitment,
    get_combination_challenge, combine_constraints
};

pub mod sumcheck;
pub use sumcheck::*;


/// Parameters of a BaseFold PCS (random foldable code): the message length `k0` (a power of two)
/// of the base code, the inverse rate `c` and the number of verifier queries `vrep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseFoldConfig {
    pub k0: usize,
    pub c: usize,
    pub vrep: usize
}

impl BaseFoldConfig {
    /// Computes the smallest query count `vrep` achieving total PCS soundness error at most
    /// `2^-target_bits` for a foldable code with `varcount` variables, base message length `k0`,
    /// inverse rate `c`, relative minimum distance `delta`, and field size `2^field_bits`, by
    /// Lemma 7 / Theorem 4 of the BaseFold paper:
    /// error `3d / (gamma * eps * |F|) + (1 - prox + d * gamma)^vrep <= 2^-target_bits`
    /// with `prox < min(1 - sqrt(1 - delta) - 1.5 * eps, (delta + d * gamma) / 3)`.
    pub fn for_soundness_from_distance(field_bits: f64, varcount: usize, k0: usize, c: usize,
        delta: f64, target_bits: f64) -> Self
    {
        assert!(k0.is_power_of_two() && (1 << varcount) >= k0);
        assert!(delta > 0.0 && delta < 1.0);
        let d = (varcount - k0.ilog2() as usize) as f64;
        if d == 0.0 {
            return Self { k0, c, vrep: 1 };
        }
        let j0 = 1.0 - (1.0 - delta).sqrt();
        // Maximize eps while keeping the additive Johnson bound above delta / 3
        let eps = (j0 - delta / 3.0) / 1.5;
        assert!(eps > 0.0, "delta too small for Johnson bound");
        let target_err = 2.0_f64.powf(-target_bits);
        let field_size = 2.0_f64.powf(field_bits);
        let mut best_vrep: Option<usize> = None;
        for shift in 2..=16 {
            let field_err = target_err / (1u64 << shift) as f64;
            let gamma = (3.0 * d) / (eps * field_size * field_err);
            let prox = (j0 - 1.5 * eps).min((delta + d * gamma) / 3.0);
            let base = 1.0 - prox + d * gamma;
            if base <= 0.0 || base >= 1.0 {
                continue;
            }
            let rem = target_err - field_err;
            let vrep = (rem.ln() / base.ln()).ceil() as usize;
            if best_vrep.is_none_or(|best| vrep < best) {
                best_vrep = Some(vrep);
            }
        }
        Self { k0, c, vrep: best_vrep.expect("no valid BaseFold query count for these parameters") }
    }

    /// The BaseFold parameters with the smallest opening, among `k0 <= 64`, for a total PCS error
    /// of at most `2^-100` for a square matrix of size `2^logsize <= 2^12` (`varcount = 2 * logsize`),
    /// by the PCS soundness of the BaseFold paper (Lemma 7, Thm 4) and Eq. 28 (Appendix C,
    /// `lambda = 128`), where `|F| ≈ 2^127.3` and `d = 2 * logsize - log k0`:
    /// - `2^9` (18 variables, `d = 12`): `Δ = 0.801`, `vrep = 224`, opening ≈ 593 kB;
    /// - `2^10` (20 variables, `d = 14`): `Δ = 0.788`, `vrep = 228`, opening ≈ 803 kB;
    /// - `2^11` (22 variables, `d = 16`): `Δ = 0.775`, `vrep = 233`, opening ≈ 1052 kB;
    /// - `2^12` (24 variables, `d = 18`): `Δ = 0.762`, `vrep = 237`, opening ≈ 1336 kB.
    ///
    /// Smaller instances have a larger `Δ` and fewer folds, so they are at least as sound as `2^9`.
    pub fn basefold_100bit(logsize: usize) -> Self {
        let vrep = match logsize {
            ..=9 => 224,
            10 => 228,
            11 => 233,
            12 => 237,
            _ => panic!("no BaseFold parameters for matrices of size 2^{logsize}")
        };
        Self { k0: 64, c: 8, vrep }
    }
}


pub struct BaseFoldCommitment<R: RingStore>{
    // NOTE: when we implement Merkle Trees, this should only contain the root
    pub code_el: Vec<El<R>>,
    pub root: Root
}

impl<R: RingStore> BaseFoldCommitment<R>
    where R::Type: SerializableElementRing
{
    pub fn new(ring: &R, code_el: Vec<El<R>>) -> Self {
        let root = merkle_root(&ring_els_to_bytes(ring, &code_el));
        Self { code_el, root }
    }
}
impl<R: RingStore> Commitment for BaseFoldCommitment<R> {
    fn root(&self) -> &Root {
        &self.root
    }
}

pub struct BaseFoldProof<R: RingStore<Type: Field>> {
    pub code_els: Vec<Vec<El<R>>>,
    // the roots of code_els, which the verifier absorbs instead of the codes
    pub code_roots: Vec<Root>,
    pub sumcheck_els: Vec<SumcheckMessage<R, 1>>,
    // hypercube evaluations of the final polynomial p(., challvec) of length k0
    pub sumcheck_last: Vec<El<R>>
}
impl<R: RingStore<Type: Field>> BaseFoldProof<R> {
    pub fn clone(&self, ring: &R) -> Self {
        Self {
            code_els: self.code_els.iter().map(|v|
                v.iter().map(|el| ring.clone_el(el)).collect()).collect(),
            code_roots: self.code_roots.clone(),
            sumcheck_els: self.sumcheck_els.iter().map(|poly| poly.clone(ring)).collect(),
            sumcheck_last: self.sumcheck_last.iter().map(|el| ring.clone_el(el)).collect()
        }
    }
}

impl<R: RingStore<Type: Field>> Proof for BaseFoldProof<R>{}


// The sumcheck-independent parameters and verifier of BaseFoldPCS, so that other provers
// (such as BlindFoldPCS) can borrow them without depending on a plaintext sumcheck type SC
pub struct BaseFoldParams<'a, F>
    where F: RingStore<Type: Field>
{
    polyring: MultivariatePolyRingImpl<F>,
    code: FoldableCode<'a, F>,
    ver_rep: Option<usize>,
    phantom: PhantomData<&'a ()>
}

impl<'a, F> BaseFoldParams<'a, F>
    where F: RingStore<Type: Field>
{
    pub fn field(&self) -> &F {
        self.code.ring()
    }

    pub fn code(&self) -> &FoldableCode<'a, F> {
        &self.code
    }

    pub fn polyring(&self) -> &MultivariatePolyRingImpl<F> {
        &self.polyring
    }

    // expected total number of bits spent on Merkle authentication paths across the whole
    // IOPP.query phase (all ver_rep repetitions, all d folding rounds). Each round's oracle is
    // committed with the standard FRI/BaseFold leaf layout, where a query's two complementary
    // codeword values (at positions mu and mu + n(dind)) are stored as Merkle siblings, so the
    // round's tree has code.n(dind) "pair slots" as its effective leaf domain. The ver_rep
    // repeated queries into that domain are batched into a single Merkle multiproof per round
    // (see avg_merkle_multiproof_bits for the derivation), which accounts not only for exact
    // query collisions (Lemma 6, Appendix D of blindzksnarks.pdf) but also for queries that are
    // merely close enough to share the upper part of their authentication path.
    pub fn avg_authpath_bits(&self) -> f64 {
        let d = self.code.d();
        let ell = self.ver_rep.unwrap();
        (0..d).map(|dind| avg_merkle_multiproof_bits(self.code.n(dind), ell)).sum()
    }

    // estimates the proof size in bits. Sumcheck round polynomials (3 field elements each) and
    // the final base-case message (k0 field elements, including k0 = 1) are sent directly (no
    // Merkle opening needed). The opened codeword values and their authentication paths are costed
    // using the expected (deduplicated) query counts and per-round path lengths from
    // avg_authpath_bits().
    pub fn proofsize(&self) -> usize {
        let d = self.code.d();
        let direct_els = 3*d + self.code.k(0);
        let bits = ZZbig.abs_log2_ceil(&self.field().characteristic(ZZbig).unwrap()).unwrap();
        let ell = self.ver_rep.unwrap();
        let avg_opened_els: f64 = (0..d).map(|dind|
            2. * expected_distinct(self.code.n(dind), ell)).sum();
        ((direct_els*bits) as f64 + avg_opened_els*(bits as f64) + self.avg_authpath_bits()).round() as usize
    }
}

impl<'a, F> BaseFoldParams<'a, F>
    where F: RingStore<Type: Field + FiniteRing>
{
    // ver_rep is Option so SpartanPIOP::new_extra can construct an unused plaintext PCS in
    // BlindSpartanPIOP without committing or generating code tables
    #[instrument(skip_all)]
    pub fn new(field: &'a F, varcount: usize, k0: usize, c: usize, ver_rep: Option<usize>) -> Self
        where F: Clone
    {
        assert!(k0.is_power_of_two() && (1 << varcount) >= k0);

        let d = if ver_rep.is_some() {
            Some(varcount - (k0.ilog2() as usize))
        } else { None };
        let code = FoldableCode::new(field, k0, c, d);

        let polyring = MultivariatePolyRingImpl::new_with_mult_table(field.clone(),
            varcount, 0, (0, 0), Global);
        // NOTE: fake polyring to efficiently test large instances
        // let polyring = MultivariatePolyRingImpl::new_with_mult_table(field.clone(),
        //     varcount, 2*varcount as u16, (0, 0), Global);

        Self {
            polyring,
            code,
            ver_rep,
            phantom: PhantomData::default()
        }
    }

    pub fn from_config(field: &'a F, varcount: usize, cfg: BaseFoldConfig) -> Self
        where F: Clone
    {
        Self::new(field, varcount, cfg.k0, cfg.c, Some(cfg.vrep))
    }

    // ver_rep query positions into the top folded code, drawn after all messages of the prover
    pub fn draw_queries(&self, fs: &Transcript) -> Vec<usize> {
        let n = self.code.n(self.code.d() - 1);
        (0..self.ver_rep.unwrap()).map(|_| fs.index_challenge(n)).collect()
    }

    pub fn get_combination_challenge(&self, n: usize, fs: &Transcript) -> Vec<El<F>> {
        get_combination_challenge(self.field(), n, fs)
    }

    pub fn combine_constraints<'c>(&self,
        constraints: Vec<(&'c dyn MultilinearWeight<F>, El<F>)>, fs: &Transcript)
        -> (El<F>, Vec<(&'c dyn MultilinearWeight<F>, El<F>)>)
    {
        combine_constraints(self.field(), constraints, fs)
    }

    // the checks of an opening, given the combined claim sum and weights (combine_constraints),
    // the challenges of the rounds (in the order they are drawn, r_{d-1} first) and the query
    // positions (draw_queries): the round polynomials against the claims, the folds of the codes
    // at the queries, and the final code. This is everything of weighted_verify except the
    // transcript, so that verifiers with another transcript (e.g. over ciphertexts) can reuse it.
    // The proof of the constraints does not need the opening of com to poly (open), which the
    // verifier of a PCS does not know
    pub fn weighted_check(&self, com: &BaseFoldCommitment<F>, sum: El<F>,
        weights: &[(&dyn MultilinearWeight<F>, El<F>)],
        proof: &BaseFoldProof<F>, challvec: &[El<F>], queries: Vec<usize>) -> bool
    {
        let d = self.code.d();
        let f = self.field();

        if proof.code_els.len() != d || proof.code_roots.len() != d || proof.sumcheck_els.len() != d ||
            challvec.len() != d || queries.len() != self.ver_rep.unwrap() ||
            proof.sumcheck_last.len() != self.code.k(0) || weights.is_empty() {
            return false;
        }

        // the round polynomials against the claims, starting from the combined claim
        let mut tmp = sum;
        for (poly, chall) in proof.sumcheck_els.iter().zip(challvec.iter()) {
            if !f.eq_el(&tmp, &f.add(poly.at(f, 0), poly.at(f, 1))) {
                return false;
            }
            tmp = poly.interp(f, chall);
        }

        // the folds of the codes at the queries
        let mut mu = queries;
        let mut topcode = &com.code_el;
        proof.code_els.iter().zip(challvec.iter()).enumerate().all(|(i, (code, chall))| {
            let dind = d - 1 - i;
            let t = self.code.t(dind);
            let inv2t = self.code.inv2t(dind);
            let mut rescode = (0..self.ver_rep.unwrap()).all(|j| {
                let interp = interpdeg1_cached(f, &t[mu[j]],
                    &topcode[mu[j]], &topcode[mu[j] + self.code.n(dind)], chall, &inv2t[mu[j]]);
                f.eq_el(&interp, &code[mu[j]])
            });
            if dind > 0 {
                mu.iter_mut().for_each(|mu_el| if *mu_el >= self.code.n(dind - 1) {
                    *mu_el -= self.code.n(dind - 1);
                });
                topcode = &code;
            } else {
                rescode &= self.code.G0code().is_code_element(&code);
            }
            rescode
        }) && ({
            let challvec = challvec.iter().rev().map(|el| f.clone_el(el)).collect_vec();
            // W(b, challvec) for the k(0) remaining b
            let wevals = combine_weights_partial(f, weights, &challvec);
            // sumcheck_last holds hypercube evaluations (length k0, including k0 = 1), so both the
            // sumcheck check and the base code check avoid any field division
            let eval = sum_over_hypercube_withscalars(f, wevals.iter(), proof.sumcheck_last.iter());
            let last_coeffs = evals_to_coeffs(f, self.code.log_k0(), &proof.sumcheck_last);
            let encm = self.code.encode(&last_coeffs);

            (0..self.code.n(0)).all(|i| f.eq_el(&encm[i], &proof.code_els[d - 1][i]))
                && f.eq_el(&tmp, &eval)
        })
    }

    fn absorb_statement<'c>(&self, com: &BaseFoldCommitment<F>,
        sigmas: impl IntoIterator<Item = &'c El<F>>, fs: &Transcript)
        where El<F>: 'c, <F as RingStore>::Type: SerializableElementRing
    {
        fs.absorb(&com.root);
        fs.absorb(&ring_els_to_bytes(self.field(), sigmas));
    }
}


pub struct BaseFoldPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>
{
    params: BaseFoldParams<'a, BSCF<SC>>,
    phantom: PhantomData<SC>
}

impl<'a, SC> BaseFoldPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>
{
    pub fn params(&self) -> &BaseFoldParams<'a, BSCF<SC>> {
        &self.params
    }

    pub fn field(&self) -> &BSCF<SC> {
        self.params.field()
    }

    pub fn code(&self) -> &FoldableCode<'a, BSCF<SC>> {
        self.params.code()
    }

    pub fn avg_authpath_bits(&self) -> f64 {
        self.params.avg_authpath_bits()
    }

    pub fn proofsize(&self) -> usize {
        self.params.proofsize()
    }
}

impl<'a, SC> BaseFoldPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>,
          <BSCF<SC> as RingStore>::Type: FiniteRing
{
    pub fn draw_queries(&self, fs: &Transcript) -> Vec<usize> {
        self.params.draw_queries(fs)
    }

    pub fn weighted_check(&self, com: &BaseFoldCommitment<BSCF<SC>>, sum: El<BSCF<SC>>,
        weights: &[(&dyn MultilinearWeight<BSCF<SC>>, El<BSCF<SC>>)],
        proof: &BaseFoldProof<BSCF<SC>>, challvec: &[El<BSCF<SC>>], queries: Vec<usize>) -> bool
    {
        self.params.weighted_check(com, sum, weights, proof, challvec, queries)
    }
}


impl<'a, F, SC> BaseFoldPCS<'a, SC>
    where F: RingStore<Type: Field + FiniteRing> + Clone, SC: BaseFoldSumcheck<'a>,
          <SC as Sumcheck<2,1>>::SCB: SumcheckBase<2, F = F>
{
    // ver_rep is Option so SpartanPIOP::new_extra can construct an unused plaintext PCS in
    // BlindSpartanPIOP without committing or generating code tables
    #[instrument(skip_all)]
    pub fn new(field: &'a F, varcount: usize, k0: usize, c: usize, ver_rep: Option<usize>) -> Self
    {
        Self {
            params: BaseFoldParams::new(field, varcount, k0, c, ver_rep),
            phantom: PhantomData::default()
        }
    }

    pub fn from_config(field: &'a F, varcount: usize, cfg: BaseFoldConfig) -> Self {
        Self::new(field, varcount, cfg.k0, cfg.c, Some(cfg.vrep))
    }
}

impl<'a, 'b, SC> MultilinearPCS<'b> for BaseFoldPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>,
          BSCF<SC>: Clone, <BSCF<SC> as RingStore>::Type: FiniteRing, 'b: 'a
{
    type Poly = MultivariatePolyRingImpl<BSCF<SC>>;
    type C = BaseFoldCommitment<BSCF<SC>>;
    type P = BaseFoldProof<BSCF<SC>>;

    fn polyring(&self) -> &Self::Poly {
        self.params.polyring()
    }

    fn proofsize(&self) -> usize {
        self.params.proofsize()
    }

    fn commit(&self, poly: &[Coeff<Self::Poly>]) -> Self::C
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        BaseFoldCommitment::new(self.field(), self.code().encode(poly))
    }
    
    fn open(&self, _com: &Self::C, _poly: &[Coeff<Self::Poly>]) -> bool {
        // TODO
        true
    }

    fn eval_slow(&self, com: &Self::C, z: &[Coeff<Self::Poly>],
        y: Coeff<Self::Poly>, poly: &El<Self::Poly>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let code = self.code();
        let polyring = self.polyring();
        let d = code.d();
        let vc = polyring.indeterminate_count();
        assert!(z.len() == vc);
        let f = self.field();

        let otherpoints = [2];

        // the messages are absorbed in the order of weighted_eval
        self.params.absorb_statement(com, [&y], fs);

        let mut polys: Vec<SumcheckMessage<BSCF<SC>,1>> = Vec::with_capacity(d);
        let eq = MultilinearBasis::new(f, &z).polynomial(polyring);
        let mut wpoly = polyring.clone_el(poly);
        let mut scpoly = polyring.mul_ref_fst(poly, eq);
        let mut hunivar = sumcheck_sum(polyring, &scpoly, vc - 1, otherpoints);
        fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
        polys.push(hunivar);

        let mut proofcodes: Vec<Vec<El<BSCF<SC>>>> = Vec::with_capacity(d);
        let mut coderoots: Vec<Root> = Vec::with_capacity(d);
        let mut topcode = &com.code_el;
        
        for dind in (0..d).rev() {
            let chall = fs.challenge(f);
            let curfreevc = vc - (d - dind);
            let challconst = polyring.create_term(self.coeffring().clone_el(&chall),
                polyring.create_monomial((0..vc).map(|_| 0)));
            wpoly = polyring.specialize(&wpoly, curfreevc, &challconst);

            proofcodes.push(
                code.t(dind).iter().zip(code.inv2t(dind).iter()).enumerate().map(|(i, (ti, ci))| {
                    interpdeg1_cached(f, ti, &topcode[i], &topcode[i + code.n(dind)], &chall, ci)
                }).collect()
            );
            topcode = &proofcodes[d - 1 - dind];
            coderoots.push(fs.absorb_oracle(&ring_els_to_bytes(f, topcode)));

            if dind != 0 {
                scpoly = polyring.specialize(&scpoly, curfreevc, &challconst);
                hunivar = sumcheck_sum(polyring, &scpoly, curfreevc - 1, otherpoints);
                fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
                polys.push(hunivar);
            }
        }
    
        assert!(code.log_k0() == vc - d);
        let mut last = get_hypercube_coeffs(polyring, &wpoly, code.log_k0());
        coeffs_to_evals_inplace(f, code.log_k0(), &mut last);
        fs.absorb(&ring_els_to_bytes(f, last.iter()));

        BaseFoldProof {
            code_els: proofcodes,
            code_roots: coderoots,
            sumcheck_els: polys,
            sumcheck_last: last
        }
    }

    fn verify(&self, com: &Self::C, z: &[Coeff<Self::Poly>],
        y: Coeff<Self::Poly>, poly: &[Coeff<Self::Poly>], proof: Self::P, fs: &Transcript) -> bool
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let w = MultilinearBasis::new(self.coeffring(), z);
        self.weighted_verify(com, vec![(&w as &dyn MultilinearWeight<_>, y)], poly, proof, fs)
    }

    fn eval(&'b self, com: &Self::C, z: Vec<Coeff<Self::Poly>>,
        y: Coeff<Self::Poly>, polycoeff: Option<&'b [Coeff<Self::Poly>]>,
        polyeval: Option<&'b [Coeff<Self::Poly>]>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let w = MultilinearBasis::new(self.coeffring(), &z);
        self.weighted_eval(com, vec![(&w as &dyn MultilinearWeight<_>, y)], polycoeff, polyeval, fs)
    }
}

impl<'a, 'b, SC> WeightedMultilinearPCS<'b> for BaseFoldPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>,
          BSCF<SC>: Clone, <BSCF<SC> as RingStore>::Type: FiniteRing, 'b: 'a
{
    #[instrument(skip_all)]
    fn weighted_verify(&self, com: &Self::C,
        constraints: Vec<(&dyn MultilinearWeight<BSCF<SC>>, Coeff<Self::Poly>)>,
        _poly: &[Coeff<Self::Poly>], proof: Self::P, fs: &Transcript) -> bool
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let vc = self.polyring().indeterminate_count();
        let f = self.coeffring();

        if constraints.is_empty() || constraints.iter().any(|(w, _)| w.varcount() != vc) {
            return false;
        }

        self.params.absorb_statement(com, constraints.iter().map(|(_, sigma)| sigma), fs);
        let (sum, weights) = self.combine_constraints(constraints, fs);

        // the rounds as the prover sent them: the round polynomial, the challenge (sampled in order
        // r_{d-1} -> r_0), with which the prover folds the code, and the root of the folded code
        let challvec = proof.sumcheck_els.iter().zip(proof.code_roots.iter()).map(|(poly, root)| {
            fs.absorb(&ring_els_to_bytes(f, poly.values()));
            let chall = fs.challenge(f);
            fs.absorb(root);
            chall
        }).collect_vec();
        fs.absorb(&ring_els_to_bytes(f, proof.sumcheck_last.iter()));

        // the queries are drawn after all messages of the prover
        let queries = self.draw_queries(fs);
        self.weighted_check(com, sum, &weights, &proof, &challvec, queries)
    }

    // needs only the hypercube evaluations of p, which the provers borrow for 'a, so they cannot
    // be computed here from polycoeff
    #[instrument(skip_all)]
    fn weighted_eval(&'b self, com: &Self::C,
        constraints: Vec<(&dyn MultilinearWeight<BSCF<SC>>, Coeff<Self::Poly>)>,
        _polycoeff: Option<&'b [Coeff<Self::Poly>]>,
        polyeval: Option<&'b [Coeff<Self::Poly>]>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let polyeval = polyeval.expect("BaseFoldPCS::eval needs the hypercube evaluations");
        let code = self.code();
        let vc = self.polyring().indeterminate_count();
        assert!(polyeval.len() == 1 << vc);
        assert!(!constraints.is_empty() && constraints.iter().all(|(w, _)| w.varcount() == vc));
        let d = code.d();
        let f = self.field();

        // every message is absorbed where it is sent, in the order weighted_verify absorbs it
        self.params.absorb_statement(com, constraints.iter().map(|(_, sigma)| sigma), fs);
        let (sum, weights) = self.combine_constraints(constraints, fs);

        let mut polys: Vec<SumcheckMessage<BSCF<SC>,1>> = Vec::with_capacity(d);

        let wsc = WeightedSumcheck::<SC>::new(f, polyeval, &weights);
        let mut hunivar = wsc.compute_round(&[], Some(sum));
        fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
        polys.push(hunivar);

        let mut proofcodes: Vec<Vec<El<BSCF<SC>>>> = Vec::with_capacity(d);
        let mut coderoots: Vec<Root> = Vec::with_capacity(d);
        let mut topcode = &com.code_el;

        let mut challvec: Vec<El<BSCF<SC>>> = Vec::with_capacity(d - 1);
        
        for dind in (0..d).rev() {
            let chall = fs.challenge(f);

            proofcodes.push({
                let (l, r) = topcode.split_at(code.n(dind));
                izip!(code.t(dind), code.inv2t(dind), l, r).map(|(ti, ci, li, ri)|
                    interpdeg1_cached(f, ti, li, ri, &chall, ci)
                ).collect()
            });
            topcode = &proofcodes[d - 1 - dind];
            coderoots.push(fs.absorb_oracle(&ring_els_to_bytes(f, topcode)));

            challvec.insert(0, chall);
            if dind != 0 {
                let tmpsum = polys[d - 1 - dind].interp(self.coeffring(), &challvec[0]);
                hunivar = wsc.compute_round(&challvec, Some(tmpsum));
                fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
                polys.push(hunivar);
            }
        }
    
        assert!(code.log_k0() == vc - d);
        let [last, _] = wsc.fold_last(&challvec);
        fs.absorb(&ring_els_to_bytes(f, last.iter()));

        // NOTE: drawn here simply to keep same FS state with verifier, in case there are subsequent
        // samples from FS
        self.draw_queries(fs);

        BaseFoldProof {
            code_els: proofcodes,
            code_roots: coderoots,
            sumcheck_els: polys,
            sumcheck_last: last
        }
    }
}


// outputs f(a) where f(X) = interpolate((x, y1), (-x, y2))
// (could possibly use feanor_math::algorithms::interpolate)
pub fn interpdeg1<F>(field: &F, x: &El<F>, y1: &El<F>, y2: &El<F>, a: &El<F>) -> El<F>
    where F: RingStore<Type: Field>
{
    interpdeg1_cached(field, x, y1, y2, a,
        &field.div(&field.one(), &field.get_ring().mul_int_ref(x, 2)))
}

pub fn interpdeg1_cached<F>(field: &F, x: &El<F>, y1: &El<F>, y2: &El<F>, a: &El<F>, c: &El<F>)
    -> El<F>
    where F: RingStore<Type: Field>
{
    let mut tmpleft = field.add_ref(a, x);
    let mut tmpright = field.sub_ref(x, a);
    field.mul_assign_ref(&mut tmpleft, y1);
    field.mul_assign_ref(&mut tmpright, y2);
    field.mul_ref_snd(field.add(tmpleft, tmpright), c)
}


#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::assert_el_eq;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::seq::VectorFn;
    use feanor_math::rings::zn::zn_64::Zn;
    use feanor_math::rings::finite::FiniteRingStore;
    use feanor_math::rings::field::AsField;

    use crate::util::gen_random;
    use crate::multilinear::{from_hypercube_coeffs, sum_over_hypercube,
        evaluate_at_fromcoeff, coeffs_to_evals, MultilinearBasisEvals};

    const VREP: Option<usize> = Some(100);
    type FieldImpl = AsField<Zn>;

    #[test]
    #[ignore]
    // NOTE: only works when instantiating larger fake polyring
    fn test_basefolding() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 7;
        let k0 = 1;
        let c = 2;
        let bf = BaseFoldPCS::<BaseFoldSumcheckBasic<_, false>>::new(&field, N, k0, c, VREP);
        let vc = bf.polyring().indeterminate_count();

        let randomcoeffs = gen_random(&field, &mut rng, 1 << vc);
        let poly = from_hypercube_coeffs(bf.polyring(), &randomcoeffs);

        let topcode = bf.commit(&randomcoeffs).code_el;

        let chall = field.random_element(rand::random::<u64>);

        let d = bf.code().d();
        let foldedcode = bf.code().t(d-1).iter().enumerate().map(|(i, ti)| {
            interpdeg1(&field, ti, &topcode[i], &topcode[i + bf.code().n(d-1)], &chall)
        }).collect_vec();

        let challconst = bf.polyring().create_term(field.clone_el(&chall),
            bf.polyring().create_monomial((0..vc).map(|_| 0)));
        let foldedevals = get_hypercube_coeffs(bf.polyring(),
            &bf.polyring().specialize(&poly, vc - 1, &challconst), vc - 1);
    
        assert!(foldedcode.len() == bf.code().n(d-1));
        assert!(foldedevals.len() == bf.code().k(d-1));

        let foldedcode2 = bf.code().encode(&foldedevals);
        assert!(foldedcode2.len() == bf.code().n(d-1));

        assert!((0..bf.code().n(d-1)).all(|i| field.eq_el(&foldedcode[i], &foldedcode2[i])));
    }

    #[test]
    #[ignore]
    // NOTE: only works when instantiating larger fake polyring
    fn test_basefoldpcs_slow() {
        
        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let k0 = 2;
        let c = 2;
        let bf = BaseFoldPCS::<BaseFoldSumcheckBasic<_, false>>::new(&field, N, k0, c, VREP);

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let poly = from_hypercube_coeffs(bf.polyring(), &randomcoeffs);

        let zinner = gen_random(&field, &mut rng, N);
        let z = (0..N).map_fn(|i| field.clone_el(&zinner[i]));
        let y = bf.polyring().evaluate(&poly, &z, bf.coeffring().identity());

        let com = bf.commit(&randomcoeffs);

        let zvec: Vec<_> = z.into_iter().collect();
        let pfs = Transcript::new();
        let proof = bf.eval_slow(&com, &zvec, field.clone_el(&y), &poly, &pfs);

        let vfs = Transcript::new();
        assert!(bf.verify(&com, &zvec, y, &randomcoeffs, proof, &vfs))
    }

    #[test]
    fn test_basefoldsumchecksum() {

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

        let randomevals = coeffs_to_evals(&field, N, &randomcoeffs);
        let bsc = BaseFoldSumcheckBasic::<_, false>::new(&field, &randomevals, zvec);
        let mut hdfast = bsc.compute_round(&[], Some(sum));
        // let mut hdfast = bsc.compute_round(&[], None);
        
        assert_el_eq!(field, &field.add(hd.at(&field, 0), hd.at(&field, 1)), &sum);
        hd.eq(&field, &hdfast);

        let mut rvec: Vec<El<FieldImpl>> = vec![];
        for ind in 1..=N-1 {
            //println!("tested: {}", ind - 1);
            let r = field.random_element(rand::random::<u64>);
            poly = polyring.specialize(&poly, N - ind,
                &polyring.create_term(field.clone_el(&r), polyring.create_monomial((0..N).map(|_| 0))));
            let sum = hd.interp(&field, &r);
            hd = sumcheck_sum(&polyring, &poly, N - ind - 1, [2]);
            assert_el_eq!(field, &field.add(hd.at(&field, 0), hd.at(&field, 1)), &sum);
            rvec.insert(0, r);
            hdfast = bsc.compute_round(&rvec, Some(sum));
            // hdfast = bsc.compute_round(&rvec, None);
            hd.eq(&field, &hdfast);
        }
    }

    // use tracing_subscriber::prelude::*;

    #[test]
    fn test_basefoldpcs_fast()
    {
        // let (chrome_layer, _guard) = tracing_chrome::ChromeLayerBuilder::new().build();
        // tracing_subscriber::registry().with(chrome_layer).init();

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();
        
        let N = 16;
        let k0 = 2;
        let c = 2;

        let bf = BaseFoldPCS::<
            // BaseFoldSumcheckBasic<_, true>
            // BaseFoldSumcheckBasic<_, false>
            BaseFoldSumcheckDoubleEfficient<_> // wow, this is almost twice as fast :)
        >::new(&field, N, k0, c, VREP);

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let z = gen_random(&field, &mut rng, N);
        let y = evaluate_at_fromcoeff(&field, N, &z, &randomcoeffs).pop().unwrap();

        let com = bf.commit(&randomcoeffs);

        let evals = coeffs_to_evals(&field, N, &randomcoeffs);
        let clonedz = z.iter().map(|el| field.clone_el(el)).collect_vec();
        let pfs = Transcript::new();
        let proof = bf.eval(&com, clonedz, field.clone_el(&y), Some(&randomcoeffs), Some(&evals), &pfs);

        let vfs = Transcript::new();
        assert!(bf.verify(&com, &z, y, &randomcoeffs, proof, &vfs));
    }

    // proves the batch of a lincheck-style constraint sum_b p(b) w(b) = sigma, for a weight w
    // without structure, and the evaluation p(z) = y, and the weight alone
    #[test]
    fn test_basefoldpcs_weighted() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 10;
        let c = 2;

        for k0 in [1, 4] {
            let bf = BaseFoldPCS::<BaseFoldSumcheckDoubleEfficient<_>>::new(&field, N, k0, c, VREP);

            let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
            let evals = coeffs_to_evals(&field, N, &randomcoeffs);
            let wevals = gen_random(&field, &mut rng, 1 << N);
            let w = MultilinearBasisEvals::new(&field, &wevals);
            let sigma = sum_over_hypercube_withscalars(&field, wevals.iter(), evals.iter());
            let z = gen_random(&field, &mut rng, N);
            let y = evaluate_at_fromcoeff(&field, N, &z, &randomcoeffs).pop().unwrap();
            let eq = MultilinearBasis::new(&field, &z);
            let constraints = |sigma: &El<FieldImpl>, y: &El<FieldImpl>|
                -> Vec<(&dyn MultilinearWeight<FieldImpl>, El<FieldImpl>)>
            {
                vec![(&w, field.clone_el(sigma)), (&eq, field.clone_el(y))]
            };

            let com = bf.commit(&randomcoeffs);
            // the verifier absorbs the roots of the oracles from the proof
            let pfs = Transcript::new();
            let proof = bf.weighted_eval(&com, constraints(&sigma, &y), Some(&randomcoeffs),
                Some(&evals), &pfs);
            let vfs = Transcript::new();
            assert!(bf.weighted_verify(&com, constraints(&sigma, &y), &randomcoeffs,
                proof.clone(&field), &vfs));
            // another root of an oracle changes the challenges of the verifier
            let mut bad = proof.clone(&field);
            bad.code_roots[0][0] ^= 1;
            assert!(!bf.weighted_verify(&com, constraints(&sigma, &y), &randomcoeffs, bad,
                &Transcript::new()));
            // a wrong statement, with the roots of the honest proof
            assert!(!bf.weighted_verify(&com, constraints(&field.add_ref_fst(&sigma, field.one()),
                &y), &randomcoeffs, proof, &Transcript::new()));

            let pfs = Transcript::new();
            let proof = bf.weighted_eval(&com, vec![(&w, field.clone_el(&sigma))],
                Some(&randomcoeffs), Some(&evals), &pfs);
            let vfs = Transcript::new();
            assert!(bf.weighted_verify(&com, vec![(&w, sigma)], &randomcoeffs, proof, &vfs));
        }
    }

    #[test]
    fn test_basefold_config_soundness() {
        for (logsize, delta, expected) in [
            (9, 0.801, 224),
            (10, 0.788, 228),
            (11, 0.775, 233),
        ] {
            let cfg = BaseFoldConfig::for_soundness_from_distance(
                127.3, 2 * logsize, 64, 8, delta, 100.0);
            assert_eq!(cfg, BaseFoldConfig::basefold_100bit(logsize));
            assert_eq!(cfg.vrep, expected);
        }
    }
    
}
