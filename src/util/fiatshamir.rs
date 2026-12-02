use std::rc::Rc;
use std::cell::RefCell;
use rand::{CryptoRng, Rng, SeedableRng, rngs::{ThreadRng, StdRng}};
use rand_seeder::Seeder;

use feanor_math::ring::{El, RingStore};
use feanor_math::rings::finite::{FiniteRing, FiniteRingStore};
use feanor_math::serialization::{SerializableElementRing, SerializeWithRing};


// the hash of an absorbed oracle, which stands in for its Merkle root (the Merkle trees are not
// implemented). The roots of the oracles of the prover are part of the proof, and the verifier
// absorbs them instead of the oracles (see Transcript)
pub type Root = [u8; 32];

// the root of data. SipHash is not cryptographic, which a real Fiat-Shamir transform would replace
// (together with this simulator), e.g. by the root of a Merkle tree over a cryptographic hash
pub fn root_of(data: &[u8]) -> Root {
    Seeder::from(data).make_seed()
}

// the raw data of the ring elements els that a transcript absorbs, e.g. a message of the prover or
// an oracle (a codeword): the concatenation of their serializations (SerializableElementRing) in
// the postcard format. It is the responsibility of every other kind of message to provide an
// analogous function, e.g. for the ciphertexts of a homomorphic encryption scheme
pub fn ring_els_to_bytes<'b, R>(ring: &R, els: impl IntoIterator<Item = &'b El<R>>) -> Vec<u8>
    where R: RingStore, R::Type: SerializableElementRing, El<R>: 'b
{
    els.into_iter().fold(Vec::new(), |data, el| postcard::to_extend(&SerializeWithRing::new(el, ring),
        data).expect("serializing a ring element into a Vec cannot fail"))
}


pub struct FiatShamirSim<RNG: Rng + CryptoRng> {
    rng: RNG
}

impl<RNG: Rng + CryptoRng> FiatShamirSim<RNG> {
    pub fn challenge<R: RingStore<Type: FiniteRing>>(&mut self, ring: &R) -> El<R> {
        let mut el = ring.random_element(|| self.rng.next_u64());
        while ring.is_zero(&el) {
            el = ring.random_element(|| self.rng.next_u64());
        }
        el
    }

    // a uniform index in 0..n, e.g. a query position of a PCS
    pub fn index_challenge(&mut self, n: usize) -> usize {
        self.rng.random_range(0..n)
    }

    pub fn get_rng(&mut self) -> &mut RNG { &mut self.rng }
}

impl<RNG: Rng + CryptoRng + SeedableRng<Seed = [u8; 32]>> FiatShamirSim<RNG> {
    // for the prover: the raw data of an oracle (e.g. a codeword from ring_els_to_bytes), i.e. a
    // message that is committed instead of sent in full. Its root is absorbed and returned, to be
    // sent in the proof, from which the verifier absorbs it (with absorb) instead
    pub fn absorb_oracle(&mut self, data: &[u8]) -> Root {
        let root = root_of(data);
        self.absorb(&root);
        root
    }

    // the raw data of a message that is sent in full (e.g. a round polynomial from
    // ring_els_to_bytes) or of a part of the statement. The rng is reseeded with the hash of its
    // state and data, where 32 bytes drawn from it stand in for its state (which captures its seed
    // and the challenges drawn since). This chains the hash over the whole transcript, so that every
    // later challenge depends on everything absorbed and on the number of challenges drawn in
    // between
    pub fn absorb(&mut self, data: &[u8]) {
        let mut state = [0u8; 32];
        self.rng.fill_bytes(&mut state);
        self.rng = RNG::from_seed(Seeder::from((state, data)).make_seed());
    }
}

impl FiatShamirSim<StdRng> {
    fn new_rng() -> StdRng {
        StdRng::seed_from_u64(69)
    }
    pub fn new() -> Self {
        Self { rng: Self::new_rng() }
    }
    pub fn reset(&mut self) {
        self.rng = Self::new_rng()
    }
}

impl FiatShamirSim<ThreadRng> {
    fn new_rng() -> ThreadRng {
        rand::rng()
    }
    pub fn new() -> Self {
        Self { rng: Self::new_rng() }
    }
    pub fn reset(&mut self) {
        self.rng = Self::new_rng()
    }
}

// TODO: is this not possible with derive?
impl<RNG: Rng + CryptoRng + Clone> Clone for FiatShamirSim<RNG> {
    fn clone(&self) -> Self {
        Self {
            rng: self.rng.clone()
        }
    } 
}


// the simulated Fiat-Shamir transcript of one run of a protocol, of which the prover and the
// verifier each start their own (Transcript::new). All sub-protocols of the run (e.g. the sumchecks
// and the PCS opening of Spartan) draw their challenges from it in the order of the protocol, and
// both sides absorb the statement and every message of the prover where it is sent, i.e. before
// the challenges that depend on it:
// - messages that are sent in full (e.g. round polynomials) are absorbed by both with absorb
// - an oracle (a committed codeword) is absorbed by the prover with absorb_oracle, which returns its
//   root for the proof. The verifier never absorbs an oracle, but absorbs the root that it received
//   in the proof with absorb (as absorb_oracle does), so that it draws the same challenges. Later,
//   the prover will add Merkle paths that prove the queried positions of the oracle against it
// After the last root, the verifier draws the randomness of its checks from the same transcript
// (e.g. the query positions of a PCS).
// Turning it into a real Fiat-Shamir transform means implementing root_of and the challenges of
// FiatShamirSim on a cryptographic hash, and committing to oracles with Merkle trees, without other
// changes to the protocols.
// The challenges are drawn by FiatShamirSim, and this wrapper exists mostly for practical reasons:
// - the places that draw only have &self (SumcheckBase::get_challenge), while drawing advances the
//   state (&mut FiatShamirSim)
// - several parts of a run hold the transcript at the same time (e.g. the base of the rowcheck
//   while the lincheck and the PCS draw), which a single &mut cannot be lent to
// - a clone of FiatShamirSim copies the state (a snapshot), whereas a clone of the transcript must
//   share it
// A shared handle (Rc<RefCell<..>>) solves all three without a lifetime parameter on every holder,
// which a &RefCell<FiatShamirSim> would need. A type alias of the handle would do as well, at the
// cost of a borrow_mut at every draw
#[derive(Clone)]
pub struct Transcript {
    fs: Rc<RefCell<FiatShamirSim<crate::FSRng>>>
}

impl Transcript {
    pub fn new() -> Self {
        Self { fs: Rc::new(RefCell::new(FiatShamirSim::<crate::FSRng>::new())) }
    }

    // see FiatShamirSim::challenge
    pub fn challenge<R: RingStore<Type: FiniteRing>>(&self, ring: &R) -> El<R> {
        self.fs.borrow_mut().challenge(ring)
    }

    // see FiatShamirSim::index_challenge
    pub fn index_challenge(&self, n: usize) -> usize {
        self.fs.borrow_mut().index_challenge(n)
    }

    // see FiatShamirSim::absorb
    pub fn absorb(&self, data: &[u8]) {
        self.fs.borrow_mut().absorb(data)
    }

    // for the prover, see FiatShamirSim::absorb_oracle
    pub fn absorb_oracle(&self, data: &[u8]) -> Root {
        self.fs.borrow_mut().absorb_oracle(data)
    }
}

impl Default for Transcript {
    fn default() -> Self {
        Self::new()
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::rings::zn::zn_64::Zn;
    use feanor_math::homomorphism::Homomorphism;

    #[test]
    fn test_util_fiatshamirsim() {

        let N = 10;
        let field = Zn::new(65537).as_field().ok().unwrap();

        let mut fs1 = FiatShamirSim::<StdRng>::new();
        let mut fs2 = FiatShamirSim::<StdRng>::new();

        (0..N).all(|_| field.eq_el(&fs1.challenge(&field), &fs2.challenge(&field)));

        (0..N).for_each(|_| {fs1.challenge(&field);});

        let mut fs3 = fs1.clone();

        (0..N).all(|_| field.eq_el(&fs1.challenge(&field), &fs3.challenge(&field)));
    }

    // two transcripts started from the seed agree, and a clone shares the state of the original
    #[test]
    fn test_util_transcript() {

        let N = 10;
        let field = Zn::new(65537).as_field().ok().unwrap();

        let (prover, verifier) = (Transcript::new(), Transcript::new());
        assert!((0..N).all(|_| field.eq_el(&prover.challenge(&field), &verifier.challenge(&field))));
        assert!((0..N).all(|_| prover.index_challenge(1 << 20) == verifier.index_challenge(1 << 20)));

        let shared = prover.clone();
        let c = shared.challenge(&field);
        assert!(field.eq_el(&c, &verifier.challenge(&field)));
        assert!(field.eq_el(&prover.challenge(&field), &verifier.challenge(&field)));
    }

    // the challenges after an absorb depend on the absorbed data and on the challenges drawn before
    #[test]
    fn test_util_transcript_absorb() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let draw = |absorbs: &[&[u8]], draws_before: usize| {
            let fs = Transcript::new();
            (0..draws_before).for_each(|_| { fs.challenge(&field); });
            absorbs.iter().for_each(|data| fs.absorb(data));
            (0..4).map(|_| fs.challenge(&field)).collect::<Vec<_>>()
        };
        let eq = |l: Vec<_>, r: Vec<_>| l.iter().zip(r.iter()).all(|(a, b)| field.eq_el(a, b));

        assert!(eq(draw(&[b"abc", b"de"], 1), draw(&[b"abc", b"de"], 1)));
        assert!(!eq(draw(&[b"abc", b"de"], 1), draw(&[b"abc", b"df"], 1)));
        assert!(!eq(draw(&[b"abc", b"de"], 1), draw(&[b"de", b"abc"], 1)));
        assert!(!eq(draw(&[b"abc", b"de"], 1), draw(&[b"abcde"], 1)));
        assert!(!eq(draw(&[b"abc", b"de"], 1), draw(&[b"abc"], 1)));
        assert!(!eq(draw(&[b"abc", b"de"], 1), draw(&[b"abc", b"de"], 2)));
        assert!(!eq(draw(&[b"abc"], 0), draw(&[], 0)));

    }

    // the verifier draws the challenges of the prover by absorbing the roots of its oracles (which
    // it receives in the proof) where the prover absorbed the oracles
    #[test]
    fn test_util_transcript_roots() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let prover = Transcript::new();
        prover.absorb(b"statement");
        let root0 = prover.absorb_oracle(b"oracle 0");
        let c0 = prover.challenge(&field);
        prover.absorb(b"message");
        let root1 = prover.absorb_oracle(b"oracle 1");
        let c1 = prover.challenge(&field);
        assert!(root0 == root_of(b"oracle 0"));

        let verify = |roots: [Root; 2]| {
            let verifier = Transcript::new();
            verifier.absorb(b"statement");
            verifier.absorb(&roots[0]);
            let v0 = verifier.challenge(&field);
            verifier.absorb(b"message");
            verifier.absorb(&roots[1]);
            field.eq_el(&c0, &v0) && field.eq_el(&c1, &verifier.challenge(&field))
        };
        assert!(verify([root0, root1]));
        assert!(!verify([root1, root0]));
        assert!(!verify([root0, root_of(b"another oracle")]));
    }

    // the serialization is deterministic and distinguishes different elements
    #[test]
    fn test_ring_els_to_bytes() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let els = [field.int_hom().map(3), field.int_hom().map(65536)];
        assert!(ring_els_to_bytes(&field, els.iter()) == ring_els_to_bytes(&field, els.iter()));
        assert!(ring_els_to_bytes(&field, els.iter()) != ring_els_to_bytes(&field, els.iter().rev()));
        assert!(ring_els_to_bytes(&field, &[]).is_empty());
    }
}
