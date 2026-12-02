use std::alloc::Global;
use std::marker::PhantomData;
use itertools::Itertools;

use tracing::instrument;
use feanor_math::integer::IntegerRingStore;
use feanor_math::ring::{RingStore, El};
use feanor_math::field::Field;
use feanor_math::serialization::SerializableElementRing;
use feanor_math::rings::finite::{FiniteRing, FiniteRingStore};
use feanor_math::algorithms::unity_root::get_prim_root_of_unity_pow2;
use feanor_math::rings::multivariate::{
    MultivariatePolyRingStore,
    multivariate_impl::MultivariatePolyRingImpl
};

use crate::util::{Coeff, CoeffRing, ZZbig, expected_distinct, avg_merkle_multiproof_bits,
    matmul::MatrixMul};
use crate::util::fiatshamir::{Transcript, Root, ring_els_to_bytes};
use crate::codes::{
    LinearCode,
    foldablecodes::{FoldableCode, RSFoldableCode}
};
use crate::multilinear::{
    MultilinearBasis, MultilinearWeight,
    evals_to_coeffs_inplace, coeffs_to_evals_inplace, evaluate_at_fromevals,
    combine_weights_partial,
    sum_over_hypercube_withscalars,
    sumcheck::{SumcheckBase, Sumcheck, ProductSumcheck, PolyEvals}
};
use crate::commit::{MultilinearPCS, WeightedMultilinearPCS, Proof};
use crate::commit::basefold::{BaseFoldCommitment, BaseFoldSumcheck, BSCF, WeightedSumcheck,
    interpdeg1_cached};


// WHIR [ACFY24b, Construction 5.1] as a PCS for linear constraints sum_x p(x) w_j(x) = sigma_j
// (see WeightedMultilinearPCS), of which the evaluation sum_x p(x) eq_z(x) = y is the special case.
// Iteration i in 0..M runs k_i rounds of the sumcheck sum_x f_i(x) W_i(x) = sigma_i, which fold
// the most significant variables of f_i first (as BaseFoldPCS does), and every iteration i >= 1
// starts by sending the oracle f_i = f_{i-1}(., alpha_{i-1}) as a codeword of the next code,
// after which the out-of-domain samples and the shift queries into f_{i-1} are added to W_i as
// eq-constraints, combined with the powers of a fresh gamma. The last iteration leaves the final
// polynomial of log k0 variables, which is sent in the clear.
//
// The codes are RS codes on smooth domains (RSFoldableCode::new_smooth): code i lives on the
// subgroup of order n / 2^i and has dimension 2^{m_i}, so that its rate decreases by 2^(k_i - 1)
// in every iteration. Its position j encodes the evaluation of the polynomial at
// code.query_point(top, j), so a shift query of f_{i-1} at position j of its folded level is the
// constraint f_i(query_point(..)) = Fold(f_{i-1}, alpha_{i-1})(j).
//
// As for BaseFoldPCS, the commitment is the codeword of f_0, and all challenges are drawn in eval
// (and replayed by verify), including the out-of-domain samples of f_0, which bind it to a single
// polynomial in the list-decoding regime. Iteration 0 batches the constraints with their
// eq-constraints ([ACFY24b, Construction 5.5]), and runs the BaseFold sumcheck if this leaves only
// a single eq_z (see WeightedSumcheck). Unlike
// [ACFY24b], the out-of-domain points are sampled uniformly from F^{m_i} instead of as pow(z, m_i)
// for z in F, which lowers the out-of-domain error per sample from 2^{m_i} / |F| to m_i / |F|.

pub struct WhirProof<R: RingStore<Type: Field>> {
    // the oracles f_1, .., f_{M-1}
    pub code_els: Vec<Vec<El<R>>>,
    // their roots, which the verifier absorbs instead of the oracles
    pub code_roots: Vec<Root>,
    // the out-of-domain answers of f_0, .., f_{M-1}. Those of f_0 belong to the commitment in
    // [ACFY24b, Sec. 2.2 and Construction 7.4, item 2] and in the public implementation
    // (Config::commit, initial_out_domain_samples), which sample them right after the oracle, so
    // that a prover cannot choose among the codewords close to f_0 after seeing the challenges of
    // the surrounding protocol. Here they follow the design of BaseFoldPCS, in which all challenges
    // of an opening are drawn in eval from the simulated Fiat–Shamir state
    pub ood_els: Vec<Vec<El<R>>>,
    // the round polynomials of all iterations
    pub sumcheck_els: Vec<PolyEvals<R, 1>>,
    // the coefficients of the final polynomial (k0 of them)
    pub final_poly: Vec<El<R>>
}

impl<R: RingStore<Type: Field>> WhirProof<R> {
    pub fn clone(&self, ring: &R) -> Self {
        let clonevec = |v: &Vec<El<R>>| v.iter().map(|el| ring.clone_el(el)).collect();
        Self {
            code_els: self.code_els.iter().map(clonevec).collect(),
            code_roots: self.code_roots.clone(),
            ood_els: self.ood_els.iter().map(clonevec).collect(),
            sumcheck_els: self.sumcheck_els.iter().map(|poly| poly.clone(ring)).collect(),
            final_poly: clonevec(&self.final_poly)
        }
    }
}

impl<R: RingStore<Type: Field>> Proof for WhirProof<R>{}


// the proximity parameter, from which the number of queries and of out-of-domain samples follow.
// The errors that only depend on the field size (sumcheck, proximity gaps, combination
// randomness) are assumed to be negligible, and no proof of work is used
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhirSoundness {
    // delta = (1 - rho) / 2, which needs no out-of-domain samples
    UniqueDecoding,
    // delta = 1 - sqrt(rho) - eta with eta = sqrt(rho) / 20, under Conjecture 1 (mutual correlated
    // agreement up to the Johnson bound)
    JohnsonBound
}

impl WhirSoundness {
    fn delta(&self, rate: f64) -> f64 {
        match self {
            WhirSoundness::UniqueDecoding => (1. - rate) / 2.,
            WhirSoundness::JohnsonBound => 1. - 1.05 * rate.sqrt()
        }
    }

    // t such that (1 - delta)^t <= 2^-sec
    pub fn queries(&self, sec: usize, rate: f64) -> usize {
        (sec as f64 / -(1. - self.delta(rate)).log2()).ceil() as usize
    }

    // s such that l^2 / 2 (vc / |F|)^s <= 2^-sec, with l the list size at delta ([ACFY24b,
    // Lemma 4.25] for out-of-domain points sampled uniformly from F^vc, so that two distinct
    // multilinear polynomials agree on one with probability at most vc / |F|). fieldbits is a lower
    // bound on log |F|
    pub fn ood_samples(&self, sec: usize, rate: f64, vc: usize, fieldbits: usize) -> usize {
        match self {
            WhirSoundness::UniqueDecoding => 0,
            WhirSoundness::JohnsonBound => {
                // l <= 1 / (2 eta sqrt(rho)) = 10 / rho
                let list = 10. / rate;
                let bits = fieldbits as f64 - (vc.max(1) as f64).log2();
                assert!(bits > 0., "the field is too small for out-of-domain samples");
                ((sec as f64 + 2. * list.log2() - 1.) / bits).ceil().max(1.) as usize
            }
        }
    }
}


// unlike BaseFoldPCS, fixed to the smooth Reed–Solomon codes of RSFoldableCode::new_smooth: the
// soundness of WHIR (and the choice of the queries and out-of-domain samples in WhirSoundness)
// relies on mutual correlated agreement of RS codes and on folding RS codewords on smooth domains
pub struct WhirPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>
{
    polyring: MultivariatePolyRingImpl<BSCF<SC>>,
    // the code of f_i for i in 0..M, where f_0 is the commitment
    codes: Vec<RSFoldableCode<'a, BSCF<SC>>>,
    // the folding factors k_i, which sum to m - log k0
    ks: Vec<usize>,
    // the number of queries t_i into f_i (shift queries for i < M - 1, final queries for M - 1)
    queries: Vec<usize>,
    // the number of out-of-domain samples s_i of f_i
    ood: Vec<usize>,
    phantom: PhantomData<&'a ()>
}

impl<'a, SC> WhirPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>
{
    pub fn field(&self) -> &BSCF<SC> {
        self.codes[0].ring()
    }

    pub fn codes(&self) -> &[RSFoldableCode<'a, BSCF<SC>>] {
        &self.codes
    }

    pub fn ks(&self) -> &[usize] {
        &self.ks
    }

    pub fn queries(&self) -> &[usize] {
        &self.queries
    }

    pub fn ood(&self) -> &[usize] {
        &self.ood
    }

    // the number of variables m_i of f_i
    pub fn varcount_at(&self, i: usize) -> usize {
        self.codes[i].k0().ilog2() as usize + self.codes[i].d()
    }

    // the folding level of f_i after its k_i rounds, at which f_i is queried
    fn folded_level(&self, i: usize) -> usize {
        self.codes[i].d() - self.ks[i]
    }

    // expected total number of bits spent on Merkle authentication paths across all queries.
    // The oracle f_i is committed with the 2^(k_i) values that a query reads (the positions
    // j + s n(folded level) for s < 2^(k_i)) in one leaf, so its tree has n(folded level) leaves,
    // into which the t_i queries are batched into a single multiproof (see BaseFoldPCS)
    pub fn avg_authpath_bits(&self) -> f64 {
        (0..self.ks.len()).map(|i| avg_merkle_multiproof_bits(
            self.codes[i].n(self.folded_level(i)), self.queries[i])).sum()
    }
}

impl<'a, SC> WhirPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>, <BSCF<SC> as RingStore>::Type: FiniteRing
{
    // the final queries into the folding of f_{M-1}, drawn after all messages of the prover. The
    // verifier checks them against the final polynomial, and the prover draws them as well (at
    // the end of eval, where it would open them in its Merkle tree), so that both transcripts end
    // in the same state
    fn draw_final_queries(&self, fs: &Transcript) -> Vec<usize> {
        let last = &self.codes[self.ks.len() - 1];
        (0..self.queries[self.ks.len() - 1]).map(|_| fs.index_challenge(last.n(0))).collect()
    }

    // absorbs the statement of an opening, i.e. the commitment and the claimed sums of the
    // constraints, before its first challenge (see BaseFoldPCS::absorb_statement)
    fn absorb_statement<'c>(&self, com: &BaseFoldCommitment<BSCF<SC>>,
        sigmas: impl IntoIterator<Item = &'c El<BSCF<SC>>>, fs: &Transcript)
        where El<BSCF<SC>>: 'c, <BSCF<SC> as RingStore>::Type: SerializableElementRing
    {
        fs.absorb(&com.root);
        fs.absorb(&ring_els_to_bytes(self.field(), sigmas));
    }

    // the prover of k rounds of a sumcheck with the round polynomials of compute_round, which
    // updates sum, the round polynomials and the challenges (latest first)
    fn sumcheck_rounds<P>(&self, k: usize, compute_round: P, sum: &mut El<BSCF<SC>>,
        polys: &mut Vec<PolyEvals<BSCF<SC>, 1>>, challvec: &mut Vec<El<BSCF<SC>>>, fs: &Transcript)
        where P: Fn(&[El<BSCF<SC>>], Option<El<BSCF<SC>>>) -> PolyEvals<BSCF<SC>, 1>,
              <BSCF<SC> as RingStore>::Type: SerializableElementRing
    {
        let f = self.field();
        for l in 0..k {
            let h = compute_round(&challvec[..l], Some(f.clone_el(sum)));
            fs.absorb(&ring_els_to_bytes(f, h.values()));
            let chall = fs.challenge(f);
            *sum = h.interp(f, &chall);
            polys.push(h);
            challvec.insert(0, chall);
        }
    }

    // estimates the proof size in bits: the round polynomials (3 field elements each), the
    // out-of-domain answers (including those of f_0) and the final polynomial are sent
    // directly, and every query opens a leaf of 2^(k_i) field elements (counted with the expected
    // number of distinct leaves, as in BaseFoldPCS::proofsize) with its authentication path
    pub fn proofsize(&self) -> usize {
        let bits = ZZbig.abs_log2_ceil(&self.field().size(ZZbig).unwrap()).unwrap();
        let direct_els = 3 * self.ks.iter().sum::<usize>() + self.ood.iter().sum::<usize>()
            + self.codes[0].k0();
        let avg_opened_els: f64 = (0..self.ks.len()).map(|i| (1 << self.ks[i]) as f64 *
            expected_distinct(self.codes[i].n(self.folded_level(i)), self.queries[i])).sum();
        ((direct_els*bits) as f64 + avg_opened_els*(bits as f64) + self.avg_authpath_bits())
            .round() as usize
    }
}


impl<'a, F, SC> WhirPCS<'a, SC>
    where F: RingStore<Type: Field + FiniteRing> + Clone, SC: BaseFoldSumcheck<'a>,
          <SC as Sumcheck<2,1>>::SCB: SumcheckBase<2, F = F>
{
    // WHIR for polynomials of varcount variables, committed at rate 1 / c, with folding factor k
    // (the last iteration folds the remainder) down to a final polynomial of k0 coefficients, at
    // sec bits of security. The field needs a subgroup of order c 2^varcount
    #[instrument(skip_all)]
    pub fn new(field: &'a F, varcount: usize, k0: usize, c: usize, k: usize, sec: usize,
        soundness: WhirSoundness) -> Self
    {
        assert!(k0.is_power_of_two() && c.is_power_of_two());
        assert!(k >= 1);
        let logk0 = k0.ilog2() as usize;
        assert!(varcount > logk0, "WHIR needs at least one round");
        let rounds = varcount - logk0;
        let mut ks = vec![k; rounds / k];
        if rounds % k != 0 {
            ks.push(rounds % k);
        }

        let logn = varcount + c.ilog2() as usize;
        let omega = get_prim_root_of_unity_pow2(field, logn)
            .expect("the field needs a subgroup of order c 2^varcount");
        let fieldbits = ZZbig.abs_log2_floor(&field.size(ZZbig).unwrap()).unwrap();

        let mut codes = Vec::with_capacity(ks.len());
        let mut queries = Vec::with_capacity(ks.len());
        let mut ood = Vec::with_capacity(ks.len());
        let mut mi = varcount;
        let mut omegai = omega;
        for i in 0..ks.len() {
            // f_i lives on the subgroup of order n / 2^i, of rate 2^(m_i) / (n / 2^i)
            let logci = logn - i - mi;
            // every code stores its own t vectors (and their inv2t), although each of them is a
            // strided subsequence of the top level of code 0 (all are powers of roots of unity of
            // smooth orders). Since the domains halve, all codes together take about twice the
            // setup of code 0 (at 2^15: 131038 against 65534 entries, 5.6 ms against 3.2 ms),
            // once in new. Sharing a single table would need a foldable code with shared, strided
            // storage
            codes.push(RSFoldableCode::new_smooth(field, k0, 1 << logci, mi - logk0, &omegai));
            let rate = 1. / (1 << logci) as f64;
            queries.push(soundness.queries(sec, rate));
            ood.push(soundness.ood_samples(sec, rate, mi, fieldbits));
            mi -= ks[i];
            omegai = field.pow(omegai, 2);
        }

        let polyring = MultivariatePolyRingImpl::new_with_mult_table(field.clone(),
            varcount, 0, (0, 0), Global);

        Self {
            polyring,
            codes,
            ks,
            queries,
            ood,
            phantom: PhantomData
        }
    }
}


impl<'a, 'b, SC> MultilinearPCS<'b> for WhirPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>,
          BSCF<SC>: Clone, <BSCF<SC> as RingStore>::Type: FiniteRing, 'b: 'a
{
    type Poly = MultivariatePolyRingImpl<BSCF<SC>>;
    type C = BaseFoldCommitment<BSCF<SC>>;
    type P = WhirProof<BSCF<SC>>;

    fn polyring(&self) -> &Self::Poly {
        &self.polyring
    }

    fn commit(&self, poly: &[Coeff<Self::Poly>]) -> Self::C
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing {
        BaseFoldCommitment::new(self.field(), self.codes[0].encode(poly))
    }

    // whether com is the commitment to the polynomial with the coefficients poly
    fn open(&self, com: &Self::C, poly: &[Coeff<Self::Poly>]) -> bool {
        let f = self.field();
        let code_el = self.codes[0].encode(poly);
        com.code_el.len() == code_el.len() &&
            com.code_el.iter().zip(code_el.iter()).all(|(l, r)| f.eq_el(l, r))
    }

    fn eval_slow(&self, _com: &Self::C, _z: &[Coeff<Self::Poly>], _y: Coeff<Self::Poly>,
        _poly: &El<Self::Poly>, _fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        unimplemented!("use WhirPCS::eval")
    }

    fn verify(&self, com: &Self::C, z: &[Coeff<Self::Poly>], y: Coeff<Self::Poly>,
        poly: &[Coeff<Self::Poly>], proof: Self::P, fs: &Transcript) -> bool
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

impl<'a, 'b, SC> WeightedMultilinearPCS<'b> for WhirPCS<'a, SC>
    where SC: BaseFoldSumcheck<'a>,
          BSCF<SC>: Clone, <BSCF<SC> as RingStore>::Type: FiniteRing, 'b: 'a
{
    #[instrument(skip_all)]
    fn weighted_verify(&self, com: &Self::C,
        constraints: Vec<(&dyn MultilinearWeight<BSCF<SC>>, Coeff<Self::Poly>)>,
        _poly: &[Coeff<Self::Poly>], proof: Self::P, fs: &Transcript) -> bool
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let f = self.field();
        let vc = self.polyring.indeterminate_count();
        let M = self.ks.len();
        let logk0 = self.codes[0].k0().ilog2() as usize;

        if constraints.is_empty() || constraints.iter().any(|(w, _)| w.varcount() != vc) ||
            com.code_el.len() != self.codes[0].n(self.codes[0].d()) ||
            proof.code_els.len() != M - 1 || proof.code_roots.len() != M - 1 || proof.ood_els.len() != M ||
            (0..M).any(|i| proof.ood_els[i].len() != self.ood[i]) ||
            proof.sumcheck_els.len() != vc - logk0 || proof.final_poly.len() != 1 << logk0 ||
            (1..M).any(|i| proof.code_els[i - 1].len() != self.codes[i].n(self.codes[i].d()))
        {
            return false;
        }
        // the proof of the constraints does not need the opening of com to poly (open), which the
        // verifier of a PCS does not know

        // all challenges, the latest first (as in BaseFoldPCS::verify), so that challvec[j]
        // belongs to variable m_M + j once all rounds ran
        let mut challvec: Vec<El<BSCF<SC>>> = Vec::with_capacity(vc - logk0);
        let mut rounds = proof.sumcheck_els.iter();
        // checks the round polynomials of an iteration with k rounds
        let mut check_rounds = |k: usize, sum: &mut El<BSCF<SC>>, challvec: &mut Vec<_>| {
            let mut res = true;
            for _ in 0..k {
                let h = rounds.next().unwrap();
                fs.absorb(&ring_els_to_bytes(f, h.values()));
                res &= f.eq_el(sum, &f.add(h.at(f, 0), h.at(f, 1)));
                let chall = fs.challenge(f);
                *sum = h.interp(f, &chall);
                challvec.insert(0, chall);
            }
            res
        };

        // iteration 0 proves the constraints together with the out-of-domain samples of f_0
        self.absorb_statement(com, constraints.iter().map(|(_, sigma)| sigma), fs);
        let oodpoints0 = (0..self.ood[0]).map(|_|
            (0..vc).map(|_| fs.challenge(f)).collect_vec()).collect_vec();
        fs.absorb(&ring_els_to_bytes(f, proof.ood_els[0].iter()));
        let oodweights = oodpoints0.iter().map(|q| MultilinearBasis::new(f, q)).collect_vec();
        let mut constraints: Vec<(&dyn MultilinearWeight<BSCF<SC>>, El<BSCF<SC>>)> = constraints;
        constraints.extend(oodweights.iter().map(|w| w as &dyn MultilinearWeight<_>)
            .zip(proof.ood_els[0].iter().map(|el| f.clone_el(el))));
        let (mut sum, weights) = self.combine_constraints(constraints, fs);
        let mut res = check_rounds(self.ks[0], &mut sum, &mut challvec);

        // the eq-constraints f_i(q) = v of the iterations 1.., with their combination coefficients,
        // which are added to sum
        let mut eqconstraints: Vec<(Vec<El<BSCF<SC>>>, El<BSCF<SC>>)> = Vec::new();
        let mut topcode: &[El<BSCF<SC>>] = &com.code_el;
        for i in 1..M {
            let mi = self.varcount_at(i);
            fs.absorb(&proof.code_roots[i - 1]);
            let oodpoints = (0..self.ood[i]).map(|_|
                (0..mi).map(|_| fs.challenge(f)).collect_vec()).collect_vec();
            fs.absorb(&ring_els_to_bytes(f, proof.ood_els[i].iter()));
            let prev = &self.codes[i - 1];
            let lev = self.folded_level(i - 1);
            let positions = (0..self.queries[i - 1]).map(|_|
                fs.index_challenge(prev.n(lev))).collect_vec();

            // the challenges of iteration i - 1, in the order they were drawn
            let alphas = challvec[..self.ks[i - 1]].iter().rev().collect_vec();
            let points = oodpoints.into_iter().zip(proof.ood_els[i].iter().map(|el|
                f.clone_el(el))).chain(positions.into_iter().map(|j| (prev.query_point(lev, j),
                    fold_at(prev, topcode, lev + self.ks[i - 1], j, &alphas)))).collect_vec();
            // the claim of iteration i - 1 keeps coefficient one
            let coeffs = self.get_combination_challenge(1 + points.len(), fs);
            for ((point, val), c) in points.into_iter().zip(coeffs.into_iter().skip(1)) {
                f.add_assign(&mut sum, f.mul_ref(&c, &val));
                eqconstraints.push((point, c));
            }

            res &= check_rounds(self.ks[i], &mut sum, &mut challvec);
            topcode = &proof.code_els[i - 1];
        }

        // the final queries: the folding of f_{M-1} agrees with the encoding of the final
        // polynomial in the base code, of which only the queried positions are computed
        let last = &self.codes[M - 1];
        fs.absorb(&ring_els_to_bytes(f, proof.final_poly.iter()));
        let positions = self.draw_final_queries(fs);
        let alphas = challvec[..self.ks[M - 1]].iter().rev().collect_vec();
        let genr = last.G0code().generator();
        res &= positions.into_iter().all(|j| {
            let enc = proof.final_poly.iter().enumerate().fold(f.zero(), |acc, (c, el)|
                f.add(acc, f.mul_ref(el, genr.get(j, c))));
            f.eq_el(&enc, &fold_at(last, topcode, self.ks[M - 1], j, &alphas))
        });

        // the final claim: sum = sum_b W(b) f_M(b), with W(b) = sum_j c_j w_j(b, challvec) +
        // sum_{(q, c)} c eq(q, (b, challvec[..])) over the eq-constraints
        let mut evals = proof.final_poly.iter().map(|el| f.clone_el(el)).collect_vec();
        coeffs_to_evals_inplace(f, logk0, &mut evals);
        let mut w = combine_weights_partial(f, &weights, &challvec);
        for (q, c) in eqconstraints {
            let r = &challvec[..(q.len() - logk0)];
            w.iter_mut().zip(MultilinearBasis::new(f, &q).evaluate_partial(r)).for_each(|(wi, ei)|
                f.add_assign(wi, f.mul_ref_snd(ei, &c)));
        }
        res && f.eq_el(&sum, &sum_over_hypercube_withscalars(f, w.iter(), evals.iter()))
    }

    #[instrument(skip_all)]
    fn weighted_eval(&'b self, com: &Self::C,
        constraints: Vec<(&dyn MultilinearWeight<BSCF<SC>>, Coeff<Self::Poly>)>,
        _polycoeff: Option<&'b [Coeff<Self::Poly>]>,
        polyeval: Option<&'b [Coeff<Self::Poly>]>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing
    {
        let polyeval = polyeval.expect("WhirPCS::eval needs the hypercube evaluations");
        let vc = self.polyring.indeterminate_count();
        assert!(polyeval.len() == 1 << vc);
        assert!(!constraints.is_empty() && constraints.iter().all(|(w, _)| w.varcount() == vc));
        let f = self.field();
        let M = self.ks.len();
        let logk0 = self.codes[0].k0().ilog2() as usize;

        let mut polys: Vec<PolyEvals<BSCF<SC>, 1>> = Vec::with_capacity(vc - logk0);
        let mut proofcodes: Vec<Vec<El<BSCF<SC>>>> = Vec::with_capacity(M - 1);
        let mut coderoots: Vec<Root> = Vec::with_capacity(M - 1);
        let mut oodels: Vec<Vec<El<BSCF<SC>>>> = Vec::with_capacity(M);
        let mut challvec: Vec<El<BSCF<SC>>> = Vec::with_capacity(vc - logk0);

        // iteration 0 proves the constraints together with the out-of-domain samples of f_0, after
        // which f_1 = p(., alpha_0) and W_1 = W_0(., alpha_0)
        // every message is absorbed where it is sent, in the order weighted_verify absorbs it
        self.absorb_statement(com, constraints.iter().map(|(_, sigma)| sigma), fs);
        let oodpoints0 = (0..self.ood[0]).map(|_|
            (0..vc).map(|_| fs.challenge(f)).collect_vec()).collect_vec();
        oodels.push(oodpoints0.iter().map(|q|
            evaluate_at_fromevals(f, vc, q, polyeval).pop().unwrap()).collect());
        fs.absorb(&ring_els_to_bytes(f, oodels[0].iter()));
        let oodweights = oodpoints0.iter().map(|q| MultilinearBasis::new(f, q)).collect_vec();
        let mut constraints: Vec<(&dyn MultilinearWeight<BSCF<SC>>, El<BSCF<SC>>)> = constraints;
        constraints.extend(oodweights.iter().map(|w| w as &dyn MultilinearWeight<_>)
            .zip(oodels[0].iter().map(|el| f.clone_el(el))));
        let (mut sum, weights) = self.combine_constraints(constraints, fs);
        let [mut g, mut w] = {
            let wsc = WeightedSumcheck::<SC>::new(f, polyeval, &weights);
            self.sumcheck_rounds(self.ks[0], |challs, s| wsc.compute_round(challs, s), &mut sum,
                &mut polys, &mut challvec, fs);
            wsc.fold_last(&challvec)
        };

        for i in 1..M {
            let mi = self.varcount_at(i);

            // the oracle f_i
            let mut coeffs = g.iter().map(|el| f.clone_el(el)).collect_vec();
            evals_to_coeffs_inplace(f, mi, &mut coeffs);
            proofcodes.push(self.codes[i].encode(&coeffs));
            coderoots.push(fs.absorb_oracle(&ring_els_to_bytes(f, &proofcodes[i - 1])));

            // the out-of-domain samples and the shift queries into f_{i-1}, whose answers the
            // verifier computes by folding f_{i-1}
            let oodpoints = (0..self.ood[i]).map(|_|
                (0..mi).map(|_| fs.challenge(f)).collect_vec()).collect_vec();
            oodels.push(oodpoints.iter().map(|q| evaluate_at_fromevals(f, mi, q, &g).pop().unwrap()).collect());
            fs.absorb(&ring_els_to_bytes(f, oodels[i].iter()));
            let prev = &self.codes[i - 1];
            let lev = self.folded_level(i - 1);
            let positions = (0..self.queries[i - 1]).map(|_|
                fs.index_challenge(prev.n(lev))).collect_vec();

            let prevcode: &[El<BSCF<SC>>] = if i == 1 { &com.code_el } else { &proofcodes[i - 2] };
            let alphas = challvec[..self.ks[i - 1]].iter().rev().collect_vec();
            let points = oodpoints.into_iter().zip(oodels[i].iter().map(|el| f.clone_el(el)))
                .chain(positions.into_iter().map(|j| (prev.query_point(lev, j),
                    fold_at(prev, prevcode, lev + self.ks[i - 1], j, &alphas)))).collect_vec();
            // the claim of iteration i - 1 keeps coefficient one
            let coeffs = self.get_combination_challenge(1 + points.len(), fs);
            for ((point, val), c) in points.into_iter().zip(coeffs.into_iter().skip(1)) {
                f.add_assign(&mut sum, f.mul_ref(&c, &val));
                w.iter_mut().zip(MultilinearBasis::new(f, &point).evals(&c)).for_each(|(wi, ei)|
                    f.add_assign(wi, ei));
            }

            // the sumcheck rounds of iteration i, after which f_{i+1} = f_i(., alpha_i) and
            // W_{i+1} = W_i(., alpha_i)
            [g, w] = {
                let psc = ProductSumcheck::new(f, &g, w);
                self.sumcheck_rounds(self.ks[i], |challs, s| psc.compute_round(challs, s),
                    &mut sum, &mut polys, &mut challvec, fs);
                psc.fold_last(&challvec[..self.ks[i]])
            };
        }

        evals_to_coeffs_inplace(f, logk0, &mut g);
        fs.absorb(&ring_els_to_bytes(f, g.iter()));

        // the final queries of the verifier, at which the prover would open f_{M-1} (see
        // draw_final_queries)
        self.draw_final_queries(fs);

        WhirProof {
            code_els: proofcodes,
            code_roots: coderoots,
            ood_els: oodels,
            sumcheck_els: polys,
            final_poly: g
        }
    }
}


// the value at position j of level lev - challs.len() of the folding of the level-lev codeword
// with challs (in the order they were drawn), from the 2^(challs.len()) values at the positions
// j + s n(lev - challs.len()) of the codeword. Level l + 1 pairs position p with p + n(l), so after
// folding l levels, the values of index s and s + half are such a pair
fn fold_at<C: FoldableCode<R: RingStore<Type: Field>>>(code: &C, codeword: &[El<C::R>], lev: usize,
    j: usize, challs: &[&El<C::R>]) -> El<C::R>
{
    let f = code.ring();
    let target = lev - challs.len();
    let nt = code.n(target);
    let mut vals = (0..(1 << challs.len())).map(|s| f.clone_el(&codeword[j + s*nt])).collect_vec();
    for (l, chall) in challs.iter().enumerate() {
        let lv = lev - l - 1;
        let half = vals.len() / 2;
        let (left, right) = vals.split_at(half);
        vals = left.iter().zip(right).enumerate().map(|(s, (ls, rs))| {
            let p = j + s*nt;
            interpdeg1_cached(f, code.t(lv).nth(p).unwrap(), ls, rs, chall,
                code.inv2t(lv).nth(p).unwrap())
        }).collect();
    }
    vals.pop().unwrap()
}


#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::rings::zn::zn_64::Zn;

    use crate::util::gen_random;
    use crate::multilinear::{MultilinearBasisEvals, evaluate_at_fromcoeff};
    use crate::commit::basefold::{BaseFoldSumcheckBasic, BaseFoldSumcheckDoubleEfficient};

    const SEC: usize = 100;

    // proves p(z) = y with WhirPCS<$sc> and verifies it; also checks that a wrong evaluation and a
    // tampered proof are rejected, and that the commitment opens to p only. A macro since eval
    // borrows the evaluations for the lifetime of the PCS
    macro_rules! whir_roundtrip {
        ($sc:ty, $field:expr, $vc:expr, $k0:expr, $c:expr, $k:expr, $soundness:expr) => {{
            let field = $field;
            let vc = $vc;
            let mut rng = rand::rng();
            let whir = WhirPCS::<$sc>::new(field, vc, $k0, $c, $k, SEC, $soundness);

            let coeffs = gen_random(field, &mut rng, 1 << vc);
            let mut evals = coeffs.iter().map(|el| field.clone_el(el)).collect_vec();
            coeffs_to_evals_inplace(field, vc, &mut evals);
            let z = gen_random(field, &mut rng, vc);
            let y = evaluate_at_fromcoeff(field, vc, &z, &coeffs).pop().unwrap();

            let com = whir.commit(&coeffs);
            assert!(whir.open(&com, &coeffs));
            // the verifier absorbs the roots of the oracles from the proof, which every tampered
            // proof below keeps
            let pfs = Transcript::new();
            let proof = whir.eval(&com, z.iter().map(|el| field.clone_el(el)).collect(),
                field.clone_el(&y), Some(&coeffs), Some(&evals), &pfs);

            let vfs = Transcript::new();
            assert!(whir.verify(&com, &z, field.clone_el(&y), &coeffs, proof.clone(field), &vfs));
            assert!(!whir.verify(&com, &z, field.add_ref_fst(&y, field.one()), &coeffs,
                proof.clone(field), &Transcript::new()));

            if !proof.code_roots.is_empty() {
                // another root of an oracle changes the challenges of the verifier
                let mut bad = proof.clone(field);
                bad.code_roots[0][0] ^= 1;
                assert!(!whir.verify(&com, &z, field.clone_el(&y), &coeffs, bad, &Transcript::new()));
            }
            let mut bad = proof.clone(field);
            field.add_assign(&mut bad.final_poly[0], field.one());
            assert!(!whir.verify(&com, &z, field.clone_el(&y), &coeffs, bad, &Transcript::new()));
            if let Some(code) = proof.code_els.first() {
                // changing a whole oracle is caught by the shift queries
                let mut bad = proof.clone(field);
                bad.code_els[0] = code.iter().map(|el| field.add_ref_fst(el, field.one())).collect();
                assert!(!whir.verify(&com, &z, field.clone_el(&y), &coeffs, bad, &Transcript::new()));
            }
            if !proof.ood_els[0].is_empty() {
                // a wrong out-of-domain answer of f_0 is caught by the sumcheck of iteration 0
                let mut bad = proof.clone(field);
                field.add_assign(&mut bad.ood_els[0][0], field.one());
                assert!(!whir.verify(&com, &z, field.clone_el(&y), &coeffs, bad, &Transcript::new()));
            }
            let mut badcoeffs = coeffs.iter().map(|el| field.clone_el(el)).collect_vec();
            field.add_assign(&mut badcoeffs[0], field.one());
            assert!(!whir.open(&com, &badcoeffs));
        }};
    }

    // proves the batch of a lincheck-style constraint sum_b p(b) w(b) = sigma, for a weight w
    // without structure, and the evaluation p(z) = y with WhirPCS<_, $sc>, and verifies it; also
    // checks that a wrong sum is rejected
    macro_rules! whir_weighted_roundtrip {
        ($sc:ty, $field:expr, $vc:expr, $k0:expr, $c:expr, $k:expr, $soundness:expr) => {{
            let field = $field;
            let vc = $vc;
            let mut rng = rand::rng();
            let whir = WhirPCS::<$sc>::new(field, vc, $k0, $c, $k, SEC, $soundness);

            let coeffs = gen_random(field, &mut rng, 1 << vc);
            let mut evals = coeffs.iter().map(|el| field.clone_el(el)).collect_vec();
            coeffs_to_evals_inplace(field, vc, &mut evals);
            let wevals = gen_random(field, &mut rng, 1 << vc);
            let w = MultilinearBasisEvals::new(field, &wevals);
            let sigma = sum_over_hypercube_withscalars(field, wevals.iter(), evals.iter());
            let z = gen_random(field, &mut rng, vc);
            let y = evaluate_at_fromcoeff(field, vc, &z, &coeffs).pop().unwrap();
            let eq = MultilinearBasis::new(field, &z);
            let constraints = |sigma: &El<FieldImpl>, y: &El<FieldImpl>|
                -> Vec<(&dyn MultilinearWeight<FieldImpl>, El<FieldImpl>)>
            {
                vec![(&w, field.clone_el(sigma)), (&eq, field.clone_el(y))]
            };

            let com = whir.commit(&coeffs);
            let pfs = Transcript::new();
            let proof = whir.weighted_eval(&com, constraints(&sigma, &y), Some(&coeffs),
                Some(&evals), &pfs);
            let vfs = Transcript::new();
            assert!(whir.weighted_verify(&com, constraints(&sigma, &y), &coeffs,
                proof.clone(field), &vfs));
            assert!(!whir.weighted_verify(&com, constraints(&field.add_ref_fst(&sigma,
                field.one()), &y), &coeffs, proof.clone(field), &Transcript::new()));

            // the weight alone
            let pfs = Transcript::new();
            let proof = whir.weighted_eval(&com, vec![(&w, field.clone_el(&sigma))], Some(&coeffs),
                Some(&evals), &pfs);
            let vfs = Transcript::new();
            assert!(whir.weighted_verify(&com, vec![(&w, sigma)], &coeffs, proof, &vfs));
        }};
    }

    type FieldImpl = feanor_math::rings::field::AsField<Zn>;

    #[test]
    fn test_whir_pcs() {
        let field = Zn::new(65537).as_field().ok().unwrap();
        for (vc, k0, c, k) in [(8, 1, 2, 1), (8, 1, 2, 3), (9, 2, 2, 2), (10, 4, 4, 4), (6, 4, 2, 2),
            (5, 1, 2, 5)]
        {
            for soundness in [WhirSoundness::UniqueDecoding, WhirSoundness::JohnsonBound] {
                whir_roundtrip!(BaseFoldSumcheckDoubleEfficient<FieldImpl>, &field, vc, k0, c, k,
                    soundness);
                whir_roundtrip!(BaseFoldSumcheckBasic<FieldImpl, true>, &field, vc, k0, c, k,
                    soundness);
            }
        }
    }

    #[test]
    fn test_whir_weighted() {
        let field = Zn::new(65537).as_field().ok().unwrap();
        for (vc, k0, c, k) in [(8, 1, 2, 3), (9, 2, 2, 2), (6, 4, 2, 2), (5, 1, 2, 5)] {
            for soundness in [WhirSoundness::UniqueDecoding, WhirSoundness::JohnsonBound] {
                whir_weighted_roundtrip!(BaseFoldSumcheckDoubleEfficient<FieldImpl>, &field, vc, k0,
                    c, k, soundness);
            }
        }
    }

    #[test]
    fn test_whir_pcs_fast() {
        // the largest instance at rate 1/2 for which F_65537 has a smooth domain
        let field = Zn::new(65537).as_field().ok().unwrap();
        for soundness in [WhirSoundness::UniqueDecoding, WhirSoundness::JohnsonBound] {
            whir_roundtrip!(BaseFoldSumcheckDoubleEfficient<FieldImpl>, &field, 15, 2, 2, 4,
                soundness);
        }
    }

    #[test]
    fn test_whir_proofsize() {
        let field = Zn::new(65537).as_field().ok().unwrap();
        let whir = WhirPCS::<BaseFoldSumcheckDoubleEfficient<_>>::new(&field, 12, 2, 2, 4, SEC,
            WhirSoundness::UniqueDecoding);
        assert!(whir.ks() == [4, 4, 3]);
        assert!(whir.codes().iter().map(|c| c.n(c.d())).collect_vec() == [1 << 13, 1 << 12, 1 << 11]);
        println!("WHIR proof size: {} bits, queries {:?}", whir.proofsize(), whir.queries());
    }
}
