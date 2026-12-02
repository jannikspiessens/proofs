use feanor_math::ring::{RingExtension, RingStore, El};
use feanor_math::rings::finite::FiniteRing;
use feanor_math::serialization::SerializableElementRing;
use feanor_math::rings::multivariate::{
    MultivariatePolyRing,
};
use crate::{
    codes::DFC,
    util::{CoeffRing, Coeff, fiatshamir::Transcript},
    multilinear::MultilinearWeight
};

pub mod basefold;

pub mod whir;

pub mod abdlop;


// Default
pub type DPCS<'a, F> = crate::commit::basefold::BaseFoldPCS<'a, DFC<'a, F>,
    crate::commit::basefold::BaseFoldSumcheckDoubleEfficient<'a, F>
>;


pub trait Proof {}

pub trait Commitment {}

// the provers and verifiers draw their challenges from the Transcript of their run (see
// Transcript), which the caller starts and passes on, and which they advance
pub trait MultilinearPCS<'a> {

    type Poly: RingStore<Type: MultivariatePolyRing>;
    type C: Commitment;
    type P: Proof;

    fn polyring(&self) -> &Self::Poly;

    fn coeffring<'b>(&'b self) -> &'b CoeffRing<Self::Poly>
        where 'a: 'b
    {
        self.polyring().get_ring().base_ring()
    }

    fn commit(&self, poly: &[Coeff<Self::Poly>]) -> Self::C
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing;
    
    fn open(&self, com: &Self::C, poly: &[Coeff<Self::Poly>]) -> bool;

    fn eval_slow(&self, com: &Self::C, z: &[Coeff<Self::Poly>],
        y: Coeff<Self::Poly>, poly: &El<Self::Poly>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing;

    fn verify(&self, com: &Self::C, z: &[Coeff<Self::Poly>],
        y: Coeff<Self::Poly>, poly: &[Coeff<Self::Poly>], proof: Self::P, fs: &Transcript) -> bool
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing;

    fn eval(&'a self, com: &Self::C, z: Vec<Coeff<Self::Poly>>,
        y: Coeff<Self::Poly>, polycoeff: Option<&'a[Coeff<Self::Poly>]>,
        polyeval: Option<&'a[Coeff<Self::Poly>]>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing;
}


// a PCS that also proves linear constraints sum_b p(b) w(b) = sigma for multilinear weights w (see
// MultilinearWeight), of which MultilinearPCS::eval and verify are the case w = eq_z. Several
// constraints (w_j, sigma_j) are combined with the coefficients of get_combination_challenge
pub trait WeightedMultilinearPCS<'a>: MultilinearPCS<'a> {

    fn weighted_eval(&'a self, com: &Self::C,
        constraints: Vec<(&dyn MultilinearWeight<CoeffRing<Self::Poly>>, Coeff<Self::Poly>)>,
        polycoeff: Option<&'a[Coeff<Self::Poly>]>,
        polyeval: Option<&'a[Coeff<Self::Poly>]>, fs: &Transcript) -> Self::P
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing;

    fn weighted_verify(&self, com: &Self::C,
        constraints: Vec<(&dyn MultilinearWeight<CoeffRing<Self::Poly>>, Coeff<Self::Poly>)>,
        poly: &[Coeff<Self::Poly>], proof: Self::P, fs: &Transcript) -> bool
        where <CoeffRing<Self::Poly> as RingStore>::Type: SerializableElementRing;

    // the combination coefficients of n constraints: one, followed by gamma^j for j in 1..n, where
    // the fresh gamma is only drawn from fs if n > 1
    fn get_combination_challenge(&self, n: usize, fs: &Transcript) -> Vec<Coeff<Self::Poly>>
        where <CoeffRing<Self::Poly> as RingStore>::Type: FiniteRing
    {
        let ring = self.coeffring();
        if n <= 1 {
            return (0..n).map(|_| ring.one()).collect();
        }
        let gamma = fs.challenge(ring);
        (0..n).scan(ring.one(), |acc, _| {
            let res = ring.clone_el(acc);
            ring.mul_assign_ref(acc, &gamma);
            Some(res)
        }).collect()
    }

    // draws the combination coefficients c_j of the constraints, and returns the combined sum
    // sum_j c_j sigma_j together with the weights w_j and their coefficients c_j, which replace
    // the sigma_j in place
    fn combine_constraints<'c>(&self,
        mut constraints: Vec<(&'c dyn MultilinearWeight<CoeffRing<Self::Poly>>, Coeff<Self::Poly>)>,
        fs: &Transcript)
        -> (Coeff<Self::Poly>, Vec<(&'c dyn MultilinearWeight<CoeffRing<Self::Poly>>, Coeff<Self::Poly>)>)
        where <CoeffRing<Self::Poly> as RingStore>::Type: FiniteRing
    {
        let ring = self.coeffring();
        let coeffs = self.get_combination_challenge(constraints.len(), fs);
        let mut sum = ring.zero();
        constraints.iter_mut().zip(coeffs).for_each(|((_, sigma), c)| {
            ring.add_assign(&mut sum, ring.mul_ref(&c, sigma));
            *sigma = c;
        });
        (sum, constraints)
    }
}
