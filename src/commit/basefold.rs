use std::alloc::Global;
use std::cell::RefCell;
use std::marker::PhantomData;
use itertools::{izip, Itertools};

use tracing::instrument;
use feanor_math::homomorphism::Homomorphism;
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
use crate::util::fiatshamir::{Transcript, Root, root_of, ring_els_to_bytes};
use crate::codes::{
    LinearCode,
    foldablecodes::{FoldableCode, RSFoldableCode}
};
use crate::multilinear::{
    MultilinearBasis, MultilinearBasisIter, MultilinearWeight,
    get_hypercube_coeffs, evals_to_coeffs_inplace, evaluate_at_fromevals,
    sum_over_hypercube_withscalars, evalscalars_to_coeffscalars,
    combine_weights_partial,
    sumcheck::{
        SumcheckBase, Sumcheck, ProductSumcheck,
        sumcheck_sum, PolyEvals
    }
};
use crate::commit::{MultilinearPCS, WeightedMultilinearPCS, Proof, Commitment};


// the codeword, which the prover keeps, and its root (see Root), which is the commitment that the
// verifier holds and absorbs (the verifier reads the codeword only at the queried positions, which
// Merkle paths will later prove against the root)
pub struct BaseFoldCommitment<R: RingStore>{
    // NOTE: when we implement Merkle Trees, this should only contain the root
    pub code_el: Vec<El<R>>,
    pub root: Root
}

impl<R: RingStore> BaseFoldCommitment<R>
    where R::Type: SerializableElementRing
{
    pub fn new(ring: &R, code_el: Vec<El<R>>) -> Self {
        let root = root_of(&ring_els_to_bytes(ring, &code_el));
        Self { code_el, root }
    }
}
impl<R: RingStore> Commitment for BaseFoldCommitment<R>{}

pub struct BaseFoldProof<R: RingStore<Type: Field>> {
    pub code_els: Vec<Vec<El<R>>>,
    // the roots of code_els, which the verifier absorbs instead of the codes
    pub code_roots: Vec<Root>,
    pub sumcheck_els: Vec<PolyEvals<R, 1>>,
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


// type alias
pub type BSCF<T> = <<T as Sumcheck<2, 1>>::SCB as SumcheckBase<2>>::F;

pub struct BaseFoldPCS<'a, C, SC>
    where SC: BaseFoldSumcheck<'a>, C: FoldableCode<R = BSCF<SC>>
{
    polyring: MultivariatePolyRingImpl<BSCF<SC>>,
    code: C,
    ver_rep: Option<usize>,
    phantom: PhantomData<&'a ()>
}

impl<'a, C, SC> BaseFoldPCS<'a, C, SC>
    where SC: BaseFoldSumcheck<'a>, C: FoldableCode<R = BSCF<SC>>
{
    pub fn field(&self) -> &BSCF<SC> {
        self.code.ring()
    }

    pub fn code(&self) -> &C {
        &self.code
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

    // estimates the proof size in bits. Sumcheck round polynomials (3 field elements each) and,
    // if k0 > 1, the final base-case message (k0 field elements) are sent directly (no Merkle
    // opening needed). The opened codeword values and their authentication paths are costed using
    // the expected (deduplicated) query counts and per-round path lengths from avg_authpath_bits().
    pub fn proofsize(&self) -> usize {
        let d = self.code.d();
        let direct_els = 3*d + if self.code.k(0) > 1 { self.code.k(0) } else { 0 };
        let bits = ZZbig.abs_log2_ceil(&self.field().characteristic(ZZbig).unwrap()).unwrap();
        let ell = self.ver_rep.unwrap();
        let avg_opened_els: f64 = (0..d).map(|dind|
            2. * expected_distinct(self.code.n(dind), ell)).sum();
        ((direct_els*bits) as f64 + avg_opened_els*(bits as f64) + self.avg_authpath_bits()).round() as usize
    }
}

impl<'a, C, SC> BaseFoldPCS<'a, C, SC>
    where SC: BaseFoldSumcheck<'a>, C: FoldableCode<R = BSCF<SC>>,
          <BSCF<SC> as RingStore>::Type: FiniteRing
{
    // the ver_rep query positions into the top folded code, drawn after all messages of the
    // prover. The verifier checks the folds at them, and the prover draws them as well (at the end
    // of eval, where it would open them in its Merkle trees), so that both transcripts end in the
    // same state
    pub fn draw_queries(&self, fs: &Transcript) -> Vec<usize> {
        let n = self.code.n(self.code.d() - 1);
        (0..self.ver_rep.unwrap()).map(|_| fs.index_challenge(n)).collect()
    }

    // the checks of an opening, given the combined claim sum and weights (combine_constraints),
    // the challenges of the rounds (in the order they are drawn, r_{d-1} first) and the query
    // positions (draw_queries): the round polynomials against the claims, the folds of the codes
    // at the queries, and the final code. This is everything of weighted_verify except the
    // transcript, so that verifiers with another transcript (e.g. over ciphertexts) can reuse it.
    // The proof of the constraints does not need the opening of com to poly (open), which the
    // verifier of a PCS does not know
    pub fn weighted_check(&self, com: &BaseFoldCommitment<BSCF<SC>>, sum: El<BSCF<SC>>,
        weights: &[(&dyn MultilinearWeight<BSCF<SC>>, El<BSCF<SC>>)],
        proof: &BaseFoldProof<BSCF<SC>>, challvec: &[El<BSCF<SC>>], queries: Vec<usize>) -> bool
    {
        let d = self.code.d();
        let f = self.field();

        if proof.code_els.len() != d || proof.code_roots.len() != d || proof.sumcheck_els.len() != d ||
            challvec.len() != d || queries.len() != self.ver_rep.unwrap() ||
            (proof.sumcheck_last.len() > 0) == (self.code.k(0) == 1) || weights.is_empty() {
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
            let t = self.code.t(dind).collect_vec();
            let inv2t = self.code.inv2t(dind).collect_vec();
            let mut rescode = (0..self.ver_rep.unwrap()).all(|j| {
                let interp = interpdeg1_cached(f, t[mu[j]],
                    &topcode[mu[j]], &topcode[mu[j] + self.code.n(dind)], chall, inv2t[mu[j]]);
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
            let mut wevals = combine_weights_partial(f, weights, &challvec);

            if self.code.k(0) == 1 {
                // TODO: avoid div by zero
                let tmpenc = self.code.encode(&[f.div(&tmp, &wevals[0])]);
                (0..self.code.c()).all(|i| f.eq_el(
                    &tmpenc[i],
                    &proof.code_els[d - 1][i]
                ))
            } else {
                let encm = self.code.encode(&proof.sumcheck_last);
                let kappa = self.code.k(0).ilog2() as usize;
                evalscalars_to_coeffscalars(f, kappa, &mut wevals);
                let eval = sum_over_hypercube_withscalars(f,
                    wevals.iter(), proof.sumcheck_last.iter());

                (0..self.code.n(0)).all(|i| {
                    f.eq_el(&encm[i], &proof.code_els[d - 1][i])
                })
                &&
                f.eq_el(&tmp, &eval)
            }
        })
    }

    // absorbs the statement of an opening, i.e. the commitment and the claimed sums of the
    // constraints, before its first challenge. The weights are not absorbed: they are fixed by the
    // protocol of the caller (e.g. the point z of an evaluation, which it draws from the same
    // transcript or absorbs itself)
    fn absorb_statement<'c>(&self, com: &BaseFoldCommitment<BSCF<SC>>,
        sigmas: impl IntoIterator<Item = &'c El<BSCF<SC>>>, fs: &Transcript)
        where El<BSCF<SC>>: 'c, <BSCF<SC> as RingStore>::Type: SerializableElementRing
    {
        fs.absorb(&com.root);
        fs.absorb(&ring_els_to_bytes(self.field(), sigmas));
    }
}


impl<'a, F, SC> BaseFoldPCS<'a, RSFoldableCode<'a, F>, SC>
    where F: RingStore<Type: Field + FiniteRing> + Clone, SC: BaseFoldSumcheck<'a>,
          <SC as Sumcheck<2,1>>::SCB: SumcheckBase<2, F = F>
{
    #[instrument(skip_all)]
    pub fn new(field: &'a F, varcount: usize, k0: usize, c: usize, ver_rep: Option<usize>) -> Self
    {
        assert!(k0.is_power_of_two());
        assert!((1 << varcount) >= k0);

        let d = if ver_rep.is_some() {
            Some(varcount - (k0.ilog2() as usize))
        } else { None };
        let code = RSFoldableCode::new(field, k0, c, d);
        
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

}

impl<'a, 'b, C, SC> MultilinearPCS<'b> for BaseFoldPCS<'a, C, SC>
    where SC: BaseFoldSumcheck<'a>, C: FoldableCode<R = BSCF<SC>>,
          BSCF<SC>: Clone, <BSCF<SC> as RingStore>::Type: FiniteRing, 'b: 'a
{
    type Poly = MultivariatePolyRingImpl<BSCF<SC>>;
    type C = BaseFoldCommitment<BSCF<SC>>;
    type P = BaseFoldProof<BSCF<SC>>;

    fn polyring(&self) -> &Self::Poly {
        &self.polyring
    }

    fn commit(&self, poly: &[Coeff<Self::Poly>]) -> Self::C
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        BaseFoldCommitment::new(self.field(), self.code.encode(poly))
    }
    
    fn open(&self, _com: &Self::C, _poly: &[Coeff<Self::Poly>]) -> bool {
        // TODO
        true
    }

    fn eval_slow(&self, com: &Self::C, z: &[Coeff<Self::Poly>],
        y: Coeff<Self::Poly>, poly: &El<Self::Poly>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let d = self.code.d();
        let vc = self.polyring().indeterminate_count();
        assert!(z.len() == vc);
        let f = self.field();

        let otherpoints = [2];

        // the messages are absorbed in the order of weighted_eval
        self.absorb_statement(com, [&y], fs);

        let mut polys: Vec<PolyEvals<BSCF<SC>,1>> = Vec::with_capacity(d);
        let eq = MultilinearBasis::new(f, &z).polynomial(&self.polyring);
        let mut wpoly = self.polyring.clone_el(poly);
        let mut scpoly = self.polyring.mul_ref_fst(poly, eq);
        let mut hunivar = sumcheck_sum(&self.polyring, &scpoly, vc - 1, otherpoints);
        fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
        polys.push(hunivar);

        let mut proofcodes: Vec<Vec<El<BSCF<SC>>>> = Vec::with_capacity(d);
        let mut coderoots: Vec<Root> = Vec::with_capacity(d);
        let mut topcode = &com.code_el;

        let mut last: Vec<El<BSCF<SC>>> = Vec::with_capacity(
            if self.code.k(0) == 1 {0} else {self.code.k(0)});
        
        for dind in (0..d).rev() {
            let chall = fs.challenge(f);
            let curfreevc = vc - (d - dind);
            let challconst = self.polyring.create_term(self.coeffring().clone_el(&chall),
                self.polyring.create_monomial((0..vc).map(|_| 0)));
            wpoly = self.polyring().specialize(&wpoly, curfreevc, &challconst);

            proofcodes.push(
                self.code.t(dind).zip(self.code.inv2t(dind)).enumerate().map(|(i, (ti, ci))| {
                    interpdeg1_cached(f, ti, &topcode[i], &topcode[i + self.code.n(dind)], &chall, ci)
                }).collect()
            );
            topcode = &proofcodes[d - 1 - dind];
            coderoots.push(fs.absorb_oracle(&ring_els_to_bytes(f, topcode)));

            if dind != 0 {
                scpoly = self.polyring().specialize(&scpoly, curfreevc, &challconst);
                hunivar = sumcheck_sum(&self.polyring, &scpoly, curfreevc - 1, otherpoints);
                fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
                polys.push(hunivar);
            }
        }
    
        assert!(self.code.k(0).ilog2() as usize == vc - d);
        if self.code.k(0) > 1 {
            last = get_hypercube_coeffs(&self.polyring, &wpoly, self.code.k(0).ilog2() as usize);
        }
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

impl<'a, 'b, C, SC> WeightedMultilinearPCS<'b> for BaseFoldPCS<'a, C, SC>
    where SC: BaseFoldSumcheck<'a>, C: FoldableCode<R = BSCF<SC>>,
          BSCF<SC>: Clone, <BSCF<SC> as RingStore>::Type: FiniteRing, 'b: 'a
{
    // replays the transcript of weighted_eval (the statement, the round polynomials with their
    // challenges and the roots of the folded codes, the final message and the queries), and then
    // runs the checks of weighted_check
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

        self.absorb_statement(com, constraints.iter().map(|(_, sigma)| sigma), fs);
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
        let vc = self.polyring.indeterminate_count();
        assert!(polyeval.len() == 1 << vc);
        assert!(!constraints.is_empty() && constraints.iter().all(|(w, _)| w.varcount() == vc));
        let d = self.code.d();
        let f = self.field();

        // every message is absorbed where it is sent, in the order weighted_verify absorbs it
        self.absorb_statement(com, constraints.iter().map(|(_, sigma)| sigma), fs);
        let (sum, weights) = self.combine_constraints(constraints, fs);

        let mut polys: Vec<PolyEvals<BSCF<SC>,1>> = Vec::with_capacity(d);

        let wsc = WeightedSumcheck::<SC>::new(f, polyeval, &weights);
        let mut hunivar = wsc.compute_round(&[], Some(sum));
        fs.absorb(&ring_els_to_bytes(f, hunivar.values()));
        polys.push(hunivar);

        let mut proofcodes: Vec<Vec<El<BSCF<SC>>>> = Vec::with_capacity(d);
        let mut coderoots: Vec<Root> = Vec::with_capacity(d);
        let mut topcode = &com.code_el;

        let mut last: Vec<El<BSCF<SC>>> = Vec::with_capacity(
            if self.code.k(0) == 1 {0} else {self.code.k(0)});

        let mut challvec: Vec<El<BSCF<SC>>> = Vec::with_capacity(d - 1);
        
        for dind in (0..d).rev() {
            let chall = fs.challenge(f);

            proofcodes.push({
                let (l, r) = topcode.split_at(self.code.n(dind));
                izip!(self.code.t(dind), self.code.inv2t(dind), l, r).map(|(ti, ci, li, ri)|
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
    
        assert!(self.code.k(0).ilog2() as usize == vc - d);
        if self.code.k(0) > 1 {
            last = {
                let [mut tmp, _] = wsc.fold_last(&challvec);
                evals_to_coeffs_inplace(&f, vc - d, &mut tmp);
                tmp
            }
        }
        fs.absorb(&ring_els_to_bytes(f, last.iter()));

        // the queries of the verifier, at which the prover would open its oracles (with Merkle
        // paths, which are not simulated). Drawing them keeps the transcript of the prover in the
        // state of the verifier's, for anything that follows this opening in a larger protocol
        self.draw_queries(fs);

        BaseFoldProof {
            code_els: proofcodes,
            code_roots: coderoots,
            sumcheck_els: polys,
            sumcheck_last: last
        }
    }
}


pub trait BaseFoldSumcheck<'a>: Sumcheck<2, 1>
{
    fn new(field: &'a BSCF<Self>, evalsref: &'a [El<BSCF<Self>>], z: Vec<El<BSCF<Self>>>) -> Self;

    fn compute_round_bsc(&self, challs: &[El<BSCF<Self>>], sum: Option<El<BSCF<Self>>>)
        -> PolyEvals<BSCF<Self>,1>;

    // p(., challs) after the rounds that drew challs. Where the workspace holds p(., challs[1..]),
    // this folds it once with challs[0] instead of passing over all evaluations of p
    fn fold_last(&self, challs: &[El<BSCF<Self>>]) -> Vec<El<BSCF<Self>>>;
}


// the prover of the sumcheck sum_x p(x) W(x) of a PCS, for W = sum_j c_j w_j: the double-efficient
// BaseFold sumcheck SC if W = eq_z, which factorises variable by variable, and otherwise the
// product sumcheck over the table of W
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
        -> PolyEvals<BSCF<SC>, 1>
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
    fn compute_round_bsc(&self, challs: &[El<F>], sum: Option<El<F>>) -> PolyEvals<F,1> {
        self.compute_round(challs, sum)
    }

    // the workspace is folded from the second round on, and not at all without TE
    fn fold_last(&self, challs: &[El<F>]) -> Vec<El<F>> {
        let field = self.scalars.field();
        let vc = self.scalars.varcount();
        let k = challs.len();
        if TE && k >= 2 {
            evaluate_at_fromevals(field, vc - k + 1, &challs[..1], &self.ws.borrow())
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

    fn final_claim(_field: &F, _ws: &[El<F>], _scalars: &[El<F>]) -> El<F> {
        // the round polynomials and the final claims are verified by BaseFoldPCS::verify
        unimplemented!()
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
            ws.shrink_to(1 << m); // NOTE: basic basefoldsumcheck reserves too much
            let vcminm = vc - m;

            // TODO: refactor this as partial evaluation but msb->lsb
            let eq = MultilinearBasisIter::new(field, &z[..vcminm]);
            bscb.get_reference()[0].chunks_exact(1 << vcminm).for_each(|chunki| ws.push(
                chunki.iter().zip(eq.clone()).fold(field.zero(), |acc, (evalj, eqj)|
                    field.add(acc, field.mul_ref(&evalj, &eqj)))
            ));
        }
        Self { bscb, m }
    }

    #[instrument(skip_all)]
    fn compute_round_bsc(&self, challs: &[El<F>], sum: Option<El<F>>) -> PolyEvals<F,1> {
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

                field.add_assign(&mut tmpother, field.mul_ref_fst(&eqk, PolyEvals::new(
                        [field.clone_el(&wszk), field.clone_el(&wsok)], [], []
                    ).degone_at(field, otherpoint)))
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
        PolyEvals::new([hzero, hone], [otherpoint], [hother])
    }

    // from round m on, the workspace holds p(., challs[1..]) as in the time-efficient prover, and
    // before it the table M of the first pass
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

    fn final_claim(field: &F, ws: &[El<F>], scalars: &[El<F>]) -> El<F> {
        BaseFoldSumcheckBasic::<'a, F, true>::final_claim(field, ws, scalars)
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
        evaluate_at_fromcoeff, coeffs_to_evals_inplace, MultilinearBasisEvals};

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
        let bf = BaseFoldPCS::<_, BaseFoldSumcheckBasic<_, false>>::new(&field, N, k0, c, VREP);
        let vc = bf.polyring().indeterminate_count();

        let randomcoeffs = gen_random(&field, &mut rng, 1 << vc);
        let poly = from_hypercube_coeffs(bf.polyring(), &randomcoeffs);

        let topcode = bf.commit(&randomcoeffs).code_el;

        let chall = field.random_element(rand::random::<u64>);

        let d = bf.code.d();
        let foldedcode = bf.code.t(d-1).enumerate().map(|(i, ti)| {
            interpdeg1(&field, ti, &topcode[i], &topcode[i + bf.code.n(d-1)], &chall)
        }).collect_vec();

        let challconst = bf.polyring().create_term(field.clone_el(&chall),
            bf.polyring().create_monomial((0..vc).map(|_| 0)));
        let foldedevals = get_hypercube_coeffs(bf.polyring(),
            &bf.polyring().specialize(&poly, vc - 1, &challconst), vc - 1);
    
        assert!(foldedcode.len() == bf.code.n(d-1));
        assert!(foldedevals.len() == bf.code.k(d-1));

        let foldedcode2 = bf.code.encode(&foldedevals);
        assert!(foldedcode2.len() == bf.code.n(d-1));

        assert!((0..bf.code.n(d-1)).all(|i| field.eq_el(&foldedcode[i], &foldedcode2[i])));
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
        let bf = BaseFoldPCS::<_, BaseFoldSumcheckBasic<_, false>>::new(&field, N, k0, c, VREP);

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

        let mut randomevals = randomcoeffs.iter().map(|el| field.clone_el(el)).collect_vec();
        coeffs_to_evals_inplace(&field, N, &mut randomevals);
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

        let bf = BaseFoldPCS::<_,
            // BaseFoldSumcheckBasic<_, true>
            // BaseFoldSumcheckBasic<_, false>
            BaseFoldSumcheckDoubleEfficient<_> // wow, this is almost twice as fast :)
        >::new(&field, N, k0, c, VREP);

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let z = gen_random(&field, &mut rng, N);
        let y = evaluate_at_fromcoeff(&field, N, &z, &randomcoeffs).pop().unwrap();

        let com = bf.commit(&randomcoeffs);

        let mut evals = randomcoeffs.iter().map(|el| field.clone_el(el)).collect_vec();
        coeffs_to_evals_inplace(&field, N, &mut evals);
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
            let bf = BaseFoldPCS::<_, BaseFoldSumcheckDoubleEfficient<_>>::new(&field, N, k0, c, VREP);

            let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
            let mut evals = randomcoeffs.iter().map(|el| field.clone_el(el)).collect_vec();
            coeffs_to_evals_inplace(&field, N, &mut evals);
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
    
}

