use tracing::instrument;

use feanor_math::seq::VectorFn;
use feanor_math::ring::{El, RingBase, RingStore, RingExtension};
use feanor_math::field::Field;
use feanor_math::homomorphism::Homomorphism;
use feanor_math::rings::multivariate::{
    MultivariatePolyRing,
    MultivariatePolyRingStore,
};

use crate::util::{bits_from_int, Coeff};

pub mod sumcheck;

pub mod spartan;


// indeterminates are ordered from encoding the lsb to encoding the msb
pub fn from_hypercube_coeffs<Poly>(polyring: &Poly, coeffs: &[Coeff<Poly>]) -> El<Poly>
    where Poly: MultivariatePolyRingStore<Type: MultivariatePolyRing>
{
    let vc = polyring.indeterminate_count();
    let ring = polyring.get_ring().base_ring();
    polyring.from_terms((0..(1 << vc)).zip(coeffs.iter()).map(|(i, coeff)|
        (ring.clone_el(coeff), polyring.create_monomial(bits_from_int(i, vc))
    )))
}

pub fn get_hypercube_coeffs<Poly>(polyring: &Poly, poly: &El<Poly>,
    dim_count: usize) -> Vec<Coeff<Poly>>
    where Poly: MultivariatePolyRingStore<Type: MultivariatePolyRing>
{
    let vc = polyring.indeterminate_count();
    let coeffring = polyring.get_ring().base_ring();
    (0..(1 << dim_count)).map(|i|
        coeffring.clone_el(
            polyring.coefficient_at(&poly, &polyring.create_monomial(bits_from_int(i, vc)))
        )
    ).collect()
}


// the multilinear polynomial eq(z, X) = prod_i (z_i X_i + (1 - z_i)(1 - X_i)), described by the
// point z. For z in {0,1}^n it is the Lagrange basis polynomial of z on the hypercube. Unlike
// MultilinearBasisEvals, which stores the 2^n values of an arbitrary multilinear polynomial, it is
// described by n elements: it evaluates at any point in O(n), its table can be streamed without
// storing it (MultilinearBasisIter), and it factorises variable by variable (as the
// double-efficient sumcheck needs)
pub struct MultilinearBasis<'a, R>
    where R: RingStore
{
    ring: &'a R,
    z: &'a [El<R>]
}

impl<'a, R: RingStore> MultilinearBasis<'a, R> {

    pub fn new(ring: &'a R, z: &'a [El<R>]) -> Self {
        Self { ring, z }
    }

    pub fn polynomial<Poly>(&self, polyring: &Poly) -> El<Poly>
        where Poly: MultivariatePolyRingStore<Type: MultivariatePolyRing<BaseRing = R>>
    {
        let zlen = self.z.len();
        let N = polyring.indeterminate_count();
        debug_assert!(zlen <= N);

        let mut res = polyring.one();
        (0..zlen).for_each(|i| {
            let tmp = polyring.add(
                polyring.create_term(
                    self.ring.sub_ref_snd(self.ring.one(), &self.z[i]),
                    polyring.create_monomial((0..N).map(|_| 0))
                ),
                polyring.create_term(
                    self.ring.sub(self.ring.get_ring().mul_int_ref(&self.z[i], 2), self.ring.one()),
                    polyring.create_monomial((0..N).map(|j| if j == i {1} else {0}))
                ),
            );
            polyring.mul_assign(&mut res, tmp);
        });
        res
    }

    // eq(z, at), with every factor z_i at_i + (1 - z_i)(1 - at_i) computed as
    // z_i (2 at_i - 1) + 1 - at_i, i.e. with one multiplication instead of two
    pub fn evaluate(&self, at: &[El<R>]) -> El<R> {
        debug_assert!(self.z.len() == at.len());
        let ring = self.ring;
        self.z.iter().zip(at).fold(ring.one(), |acc, (zi, ri)| {
            let twormo = ring.sub(ring.add_ref(ri, ri), ring.one());
            ring.mul(acc, ring.add(ring.mul_ref_fst(zi, twormo), ring.sub_ref_snd(ring.one(), ri)))
        })
    }

    pub fn evaluate_athc(&self, at: Vec<usize>) -> El<R> {
        debug_assert!(self.z.len() == at.len());
        debug_assert!(at.iter().all(|x| *x == 0 || *x == 1));
        self.z.iter().zip(at).fold(self.ring.one(), |acc, (zi, ri)|
            self.ring.mul(acc, if ri == 0 {
                self.ring.sub_ref_snd(self.ring.one(), zi)
            } else { self.ring.clone_el(zi) })
        )
    }
}

// streams the table of a MultilinearBasis, i.e. eq(z, b) for all b in {0,1}^n (lsb first), without
// storing it. It keeps the suffix products prod_{i >= l} eq(z_i, b_i) of the current b, of which
// the step to b + 1 recomputes those of the bits that change, i.e. two multiplications per element
// on average and no divisions, so z may contain zero and one
pub struct MultilinearBasisIter<'a, R>
    where R: RingStore
{
    mb: MultilinearBasis<'a, R>,
    ind: usize,
    size: usize,
    // omz[i] = 1 - z_i
    omz: Vec<El<R>>,
    // suffix[l] = prod_{i >= l} eq(z_i, b_i) for the current b, so suffix[0] = eq(z, b)
    suffix: Vec<El<R>>
}

impl<'a, R> MultilinearBasisIter<'a, R>
    where R: RingStore
{
    pub fn new(ring: &'a R, z: &'a [El<R>]) -> Self {
        MultilinearBasisIter::from_basis(MultilinearBasis::new(ring, z))
    }

    fn from_basis(mb: MultilinearBasis<'a, R>) -> Self {
        let ring = mb.ring;
        let size = 1 << mb.z.len();
        let omz = mb.z.iter().map(|zi| ring.sub_ref_snd(ring.one(), zi)).collect();
        let mut res = Self { mb, ind: 0, size, omz, suffix: Vec::new() };
        res.reset();
        res
    }

    // restarts at b = 0, whose suffix products are those of 1 - z_i
    pub fn reset(&mut self) {
        let ring = self.mb.ring;
        let n = self.mb.z.len();
        self.ind = 0;
        self.suffix = (0..=n).map(|_| ring.one()).collect();
        for l in (0..n).rev() {
            self.suffix[l] = ring.mul_ref(&self.suffix[l + 1], &self.omz[l]);
        }
    }
}

impl<'a, R> Clone for MultilinearBasisIter<'a, R>
    where R: RingStore
{
    fn clone(&self) -> Self {
        let ring = self.mb.ring;
        Self {
            mb: MultilinearBasis::new(ring, self.mb.z),
            ind: self.ind,
            size: self.size,
            omz: self.omz.iter().map(|el| ring.clone_el(el)).collect(),
            suffix: self.suffix.iter().map(|el| ring.clone_el(el)).collect()
        }
    }
}

// iterates over hypercube evals in lsb to msb order
impl<'a, R> Iterator for MultilinearBasisIter<'a, R>
    where R: RingStore
{
    type Item = El<R>;

    fn next(&mut self) -> Option<Self::Item> {
        let ring = self.mb.ring;
        if self.ind == self.size {
            return None;
        }
        let res = ring.clone_el(&self.suffix[0]);
        self.ind += 1;
        if self.ind < self.size {
            // b + 1 sets bit j and clears the bits below it, so only their factors change
            let j = self.ind.trailing_zeros() as usize;
            self.suffix[j] = ring.mul_ref(&self.suffix[j + 1], &self.mb.z[j]);
            for l in (0..j).rev() {
                self.suffix[l] = ring.mul_ref(&self.suffix[l + 1], &self.omz[l]);
            }
        }
        Some(res)
    }
}


// a multilinear weight polynomial w, as in the linear constraint sum_b p(b) w(b) = sigma on a
// multilinear polynomial p. For w = eq_z this is the evaluation p(z) = sigma, and for a random
// combination of the rows of the R1CS matrices it is the lincheck of Spartan
// (see also SumcheckBase::get_weight)
pub trait MultilinearWeight<R: RingStore> {

    fn ring(&self) -> &R;

    fn varcount(&self) -> usize;

    // scalar * w(b) for all b in {0,1}^varcount, lsb first
    fn evals(&self, scalar: &El<R>) -> Vec<El<R>>;

    // w(b, r) for all b in {0,1}^(varcount - r.len()), lsb first, where r holds the values of the
    // last r.len() variables (the lowest first, as for evaluate_at_fromevals)
    fn evaluate_partial(&self, r: &[El<R>]) -> Vec<El<R>>;

    // the pairs (w(b, 0, r), w(b, 1, r)) for all b in {0,1}^(varcount - r.len() - 1), lsb first,
    // and the single pair (w(r), 0) if r holds all variables; these are the scalars of a sumcheck
    // with weight w after the challenges r. By default from the table of evaluate_partial, while
    // a weight that factorises variable by variable can stream them
    fn scalar_pairs<'b>(&'b self, r: &[El<R>]) -> Box<dyn Iterator<Item = (El<R>, El<R>)> + 'b>
        where R: 'b
    {
        scalar_pairs_from_table(self, r)
    }

    // Some(z) if w = eq_z. The double-efficient BaseFold sumcheck needs w to factorise variable by
    // variable, which for now is only exploited for eq_z
    fn as_eq(&self) -> Option<&[El<R>]> { None }
}

// the default of MultilinearWeight::scalar_pairs: the two halves of the table of w(., r)
fn scalar_pairs_from_table<'w, R, W>(w: &'w W, r: &[El<R>])
    -> Box<dyn Iterator<Item = (El<R>, El<R>)> + 'w>
    where R: RingStore + 'w, W: MultilinearWeight<R> + ?Sized
{
    let ring = w.ring();
    let half = 1 << (w.varcount() - r.len()).saturating_sub(1);
    let mut zero = w.evaluate_partial(r);
    let mut one = zero.split_off(half.min(zero.len()));
    one.resize_with(half, || ring.zero());
    Box::new(zero.into_iter().zip(one))
}

impl<'a, R: RingStore<Type: Field>> MultilinearWeight<R> for MultilinearBasis<'a, R> {

    fn ring(&self) -> &R {
        self.ring
    }

    fn varcount(&self) -> usize {
        self.z.len()
    }

    // doubles the table once per variable (MultilinearBasisIter streams it instead)
    fn evals(&self, scalar: &El<R>) -> Vec<El<R>> {
        let ring = self.ring;
        let mut res = Vec::with_capacity(1 << self.z.len());
        res.push(ring.clone_el(scalar));
        for zi in self.z {
            let one = res.iter().map(|el| ring.mul_ref(el, zi)).collect::<Vec<_>>();
            res.iter_mut().zip(one.iter()).for_each(|(el, oel)| ring.sub_assign_ref(el, oel));
            res.extend(one);
        }
        res
    }

    fn evaluate_partial(&self, r: &[El<R>]) -> Vec<El<R>> {
        let k = self.z.len() - r.len();
        MultilinearBasis::new(self.ring, &self.z[..k])
            .evals(&MultilinearBasis::new(self.ring, &self.z[k..]).evaluate(r))
    }

    // streams the pairs without a table: with c = eq(z[k..], r) for the k remaining variables,
    // w(b, x, r) = c eq(z_{k-1}, x) eq(z[..k-1], b), so the pair of b is eq(z[..k-1], b) times
    // (c (1 - z_{k-1}), c z_{k-1})
    fn scalar_pairs<'b>(&'b self, r: &[El<R>]) -> Box<dyn Iterator<Item = (El<R>, El<R>)> + 'b>
        where R: 'b
    {
        let ring = self.ring;
        let k = self.z.len() - r.len();
        let c = MultilinearBasis::new(ring, &self.z[k..]).evaluate(r);
        if k == 0 {
            return Box::new(std::iter::once((c, ring.zero())));
        }
        let zcur = &self.z[k - 1];
        let cz = ring.mul_ref_fst(&c, ring.sub_ref_snd(ring.one(), zcur));
        let co = ring.mul_ref_snd(c, zcur);
        Box::new(MultilinearBasisIter::new(ring, &self.z[..(k - 1)]).map(move |eqb|
            (ring.mul_ref(&cz, &eqb), ring.mul_ref_fst(&co, eqb))))
    }

    fn as_eq(&self) -> Option<&[El<R>]> {
        Some(self.z)
    }
}

// an arbitrary multilinear polynomial w, given by its evaluations on the hypercube (lsb first),
// i.e. by its coordinates in the basis of the MultilinearBasis polynomials eq(b, X) for b in
// {0,1}^n: w(X) = sum_b w(b) eq(b, X). Unlike MultilinearBasis, which describes a single basis
// polynomial by its point, it stores all 2^n values and has no structure to exploit: it evaluates
// at a point in O(2^n) and does not factorise, e.g. as the weight of the lincheck of Spartan
pub struct MultilinearBasisEvals<'a, R>
    where R: RingStore
{
    ring: &'a R,
    evals: &'a [El<R>]
}

impl<'a, R: RingStore> MultilinearBasisEvals<'a, R> {

    pub fn new(ring: &'a R, evals: &'a [El<R>]) -> Self {
        assert!(evals.len().is_power_of_two());
        Self { ring, evals }
    }
}

impl<'a, R: RingStore> MultilinearWeight<R> for MultilinearBasisEvals<'a, R> {

    fn ring(&self) -> &R {
        self.ring
    }

    fn varcount(&self) -> usize {
        self.evals.len().ilog2() as usize
    }

    fn evals(&self, scalar: &El<R>) -> Vec<El<R>> {
        self.evals.iter().map(|el| self.ring.mul_ref(el, scalar)).collect()
    }

    fn evaluate_partial(&self, r: &[El<R>]) -> Vec<El<R>> {
        evaluate_at_fromevals(self.ring, self.varcount(), r, self.evals)
    }
}

// sum_j c_j w_j(b, r) for all b in {0,1}^(varcount - r.len()), for the weights w_j with the
// coefficients c_j, as the final claims of the verifiers of BaseFoldPCS and WhirPCS need
pub fn combine_weights_partial<R: RingStore>(ring: &R,
    weights: &[(&dyn MultilinearWeight<R>, El<R>)], r: &[El<R>]) -> Vec<El<R>>
{
    let (first, rest) = weights.split_first().expect("no weights to combine");
    let mut res = first.0.evaluate_partial(r).into_iter().map(|el|
        ring.mul_ref_snd(el, &first.1)).collect::<Vec<_>>();
    rest.iter().for_each(|(w, c)| res.iter_mut().zip(w.evaluate_partial(r)).for_each(|(resi, wi)|
        ring.add_assign(resi, ring.mul_ref_snd(wi, c))));
    res
}


// evaluates the last at.len() variables of the multilinear polynomial with the hypercube
// evaluations evals (at[0] being the value of the lowest of them). It folds the most significant
// variable first as (1 - a) l + a r, which is faster both than l + a (r - l) and than inner
// products with the table of eq, and at may be empty or contain zero and one
pub fn evaluate_at_fromevals<R: RingStore>(ring: &R, logsize: usize, at: &[El<R>], evals: &[El<R>])
    -> Vec<El<R>>
{
    assert!(1 << logsize == evals.len() && at.len() <= logsize);
    let Some((atop, arest)) = at.split_last() else {
        return evals.iter().map(|el| ring.clone_el(el)).collect()
    };
    // the first fold writes into a new vector of half the size, the others are in place
    let oma = ring.sub_ref_snd(ring.one(), atop);
    let (l, r) = evals.split_at(evals.len() / 2);
    let mut res = l.iter().zip(r).map(|(li, ri)|
        ring.add(ring.mul_ref(li, &oma), ring.mul_ref(ri, atop))).collect::<Vec<_>>();
    evaluate_at_fromevals_inplace(ring, logsize - 1, arest, &mut res);
    res.truncate(1 << (logsize - at.len()));
    res
}

// evaluate_at_fromevals in place, which leaves the result in the first 2^(logsize - at.len())
// entries of evals
#[instrument(skip_all)]
pub fn evaluate_at_fromevals_inplace<R: RingStore>(ring: &R, logsize: usize, at: &[El<R>],
    evals: &mut [El<R>])
{
    assert!(1 << logsize == evals.len() && at.len() <= logsize);
    let mut len = evals.len();
    for a in at.iter().rev() {
        let oma = ring.sub_ref_snd(ring.one(), a);
        let (l, r) = evals[..len].split_at_mut(len / 2);
        l.iter_mut().zip(r.iter()).for_each(|(li, ri)|
            *li = ring.add(ring.mul_ref(li, &oma), ring.mul_ref(ri, a)));
        len /= 2;
    }
}


// evaluates the last at.len() variables of the multilinear polynomial with the coefficients coeff
// (at[0] being the value of the lowest of them), and returns the coefficients of the remaining
// polynomial. As evaluate_at_fromevals, it folds the most significant variable first, here as
// lo + a hi, and at may be empty
pub fn evaluate_at_fromcoeff<R>(ring: &R, logsize: usize, at: &[El<R>], coeff: &[El<R>]) -> Vec<El<R>>
    where R: RingStore
{
    assert!(1 << logsize == coeff.len() && at.len() <= logsize);
    let Some((atop, arest)) = at.split_last() else {
        return coeff.iter().map(|el| ring.clone_el(el)).collect()
    };
    // the first fold writes into a new vector of half the size, the others are in place
    let (lo, hi) = coeff.split_at(coeff.len() / 2);
    let mut res = lo.iter().zip(hi).map(|(l, h)| ring.add_ref_fst(l, ring.mul_ref(h, atop)))
        .collect::<Vec<_>>();
    let mut len = res.len();
    for a in arest.iter().rev() {
        let (lo, hi) = res[..len].split_at_mut(len / 2);
        lo.iter_mut().zip(hi.iter()).for_each(|(l, h)| ring.add_assign(l, ring.mul_ref(h, a)));
        len /= 2;
    }
    res.truncate(len);
    res
}


#[allow(dead_code)]
pub fn sum_over_hypercube_fromcoeff<R, I>(ring: &R, size: usize, coeff: I) -> El<R>
    where R: RingStore, I: Iterator<Item = El<R>>
{
    assert!(size.is_power_of_two());
    let vc = size.ilog2() as usize;
    coeff.enumerate().fold(ring.zero(), |acc, (i, c)|
        ring.add(acc, ring.get_ring().mul_int(c,
            (size >> bits_from_int(i, vc).filter(|b| *b == 1).count()) as i32)
        )
    )
}


// here, each term in the sum has a scalar
pub fn sum_over_hypercube_withscalars<'a, R, I, J>(ring: &'a R, scalars: I, coeff: J) -> El<R>
    where R: RingStore, I: Iterator<Item = &'a El<R>>, J: Iterator<Item = &'a El<R>>
{
    coeff.zip(scalars).fold(ring.zero(), |acc, (c, csc)| ring.add(acc, ring.mul_ref(c, csc)))
}


// helper for sum_over_hypercube_withscalars
pub fn evalscalars_to_coeffscalars<'a, R>(ring: &'a R, logsize: usize, scalars: &mut [El<R>])
    where R: RingStore
{
    debug_assert!(scalars.len() == 1 << logsize);
    (1..=logsize).for_each(|i| {
        let chunksize = 1 << i;
        let halfchunk = 1 << (i - 1);
        scalars.chunks_mut(chunksize).for_each(|chunk| {
            let (l, r) = chunk.split_at_mut(halfchunk);
            l.iter_mut().zip(r).for_each(|(li, ri)| ring.add_assign_ref(li, ri));
        });
    });
}


pub fn coeffs_to_evals<R: RingStore>(ring: &R, logsize: usize, coeffs: &[El<R>]) -> Vec<El<R>> {
    let mut res = coeffs.iter().map(|el| ring.clone_el(el)).collect::<Vec<_>>();
    coeffs_to_evals_inplace(ring, logsize, &mut res);
    res
}

pub fn coeffs_to_evals_inplace<R: RingStore>(ring: &R, logsize: usize, coeffs: &mut [El<R>]) {
    debug_assert!(coeffs.len() == 1 << logsize);
    (1..=logsize).for_each(|i| {
        let chunksize = 1 << i;
        let halfchunk = 1 << (i - 1);
        coeffs.chunks_mut(chunksize).for_each(|chunk| {
            let (l, r) = chunk.split_at_mut(halfchunk);
            r.iter_mut().zip(l).for_each(|(ri, li)| ring.add_assign_ref(ri, li));
        });
    });
}

pub fn evals_to_coeffs<R: RingStore>(ring: &R, logsize: usize, evals: &[El<R>]) -> Vec<El<R>> {
    let mut res = evals.iter().map(|el| ring.clone_el(el)).collect::<Vec<_>>();
    evals_to_coeffs_inplace(ring, logsize, &mut res);
    res
}

pub fn evals_to_coeffs_inplace<R: RingStore>(ring: &R, logsize: usize, evals: &mut [El<R>]) {
    (1..=logsize).for_each(|i| {
        let chunksize = 1 << i;
        let halfchunk = 1 << (i - 1);
        evals.chunks_mut(chunksize).for_each(|chunk| {
            let (l, r) = chunk.split_at_mut(halfchunk);
            r.iter_mut().zip(l).for_each(|(ri, li)| ring.sub_assign_ref(ri, li));
        });
    });
}


pub fn sum_over_hypercube<Poly>(polyring: &Poly, poly: &El<Poly>,
    dim_count: usize, suffix: &[Coeff<Poly>]) -> Coeff<Poly>
    where Poly: MultivariatePolyRingStore<Type: MultivariatePolyRing>
{
    let coeffring = polyring.get_ring().base_ring();
    let vc = polyring.indeterminate_count();
    assert!(dim_count + suffix.len() == vc);

    (0..(1 << dim_count)).map(|i| {
        let bs = bits_from_int(i, dim_count).map(|b| coeffring.int_hom().map(b as i32)).collect::<Vec<_>>();
        polyring.evaluate(&poly,
            (0..vc).map_fn(|i|
                if i < dim_count {
                    coeffring.clone_el(&bs[i])
                } else {
                    coeffring.clone_el(&suffix[i - dim_count])
                }
            ),
            coeffring.identity())
    }).fold(coeffring.zero(), |acc, x| coeffring.add(acc, x))
}




#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::rings::zn::zn_64::Zn;
    use feanor_math::assert_el_eq;
    use feanor_math::rings::multivariate::multivariate_impl::MultivariatePolyRingImpl;

    use crate::util::gen_random;

    #[test]
    fn test_hypercube_coeffs() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let polyring = MultivariatePolyRingImpl::new(field.clone(), N);

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let poly = from_hypercube_coeffs(&polyring, &randomcoeffs);

        let mut coeffs = get_hypercube_coeffs(&polyring, &poly, N);

        assert!(randomcoeffs.iter().zip(coeffs.iter()).all(|(l, r)| field.eq_el(l, r)));

        coeffs_to_evals_inplace(&field, N, &mut coeffs);
        let evals = (0..(1 << N)).map(|j| polyring.evaluate(&poly,
            (0..N).map_fn(|n| field.int_hom().map(((j >> n) & 1) as i32)),
            field.identity())).collect::<Vec<_>>();

        assert!(evals.iter().zip(coeffs.iter()).all(|(l, r)| field.eq_el(l, r)));

        evals_to_coeffs_inplace(&field, N, &mut coeffs);

        assert!(randomcoeffs.iter().zip(coeffs.iter()).all(|(l, r)| field.eq_el(l, r)));
    }

    #[test]
    fn test_hypercube_folding() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 7;
        let polyring = MultivariatePolyRingImpl::new(field.clone(), N);

        let randomcoeffs = gen_random(&field, &mut rng, 1 << N);
        let poly = from_hypercube_coeffs(&polyring, &randomcoeffs);
        let evals = (0..(1 << N)).map(|j| polyring.evaluate(&poly,
            (0..N).map_fn(|n| field.int_hom().map(((j >> n) & 1) as i32)),
            field.identity())).collect::<Vec<_>>();
    
        let rs = gen_random(&field, &mut rng, N);

        let mut foldedpoly = polyring.clone_el(&poly);
        assert!((0..N).rev().all(|i| {
            let rconst = polyring.create_term(field.clone_el(&rs[i]),
                polyring.create_monomial((0..N).map(|_| 0)));
            foldedpoly = polyring.specialize(&foldedpoly, i, &rconst);
            let foldedpolycoeffs = get_hypercube_coeffs(&polyring, &foldedpoly, i);
            let foldedpolyevals = (0..(1 << i)).map(|j| polyring.evaluate(&foldedpoly,
                    (0..N).map_fn(|n| field.int_hom().map(((j >> n) & 1) as i32)),
                    field.identity())).collect::<Vec<_>>();

            let foldedcoeffs = evaluate_at_fromcoeff(&field, N, &rs[i..], &randomcoeffs);
            let mut foldedevals = evals.iter().map(|el| field.clone_el(el)).collect::<Vec<_>>();
            evaluate_at_fromevals_inplace(&field, N, &rs[i..], &mut foldedevals);

            let res1 = foldedevals.iter().zip(foldedpolyevals.iter()).all(|(l, r)|
                field.eq_el(&l, r));

            assert!(foldedcoeffs.len() == foldedpolycoeffs.len());
            let res2 = foldedcoeffs.iter().zip(foldedpolycoeffs.iter()).all(|(l, r)|
                field.eq_el(&l, r));
            res1 && res2
        }));
    }

    #[test]
    fn test_multilinear_basis() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let polyring = MultivariatePolyRingImpl::new(field.clone(), N);

        let randint = rand::random_range(0..(1 << N));
        let z: Vec<_> = bits_from_int(randint, N).map(|b|
            field.int_hom().map(b as i32)).collect();

        let mb = MultilinearBasis::new(&field, &z);
        let eq = mb.polynomial(&polyring);

        assert!((0..(1 << N)).all(|i| {
            let eval = polyring.evaluate(&eq,
                (0..N).map_fn(|n| field.int_hom().map(((i >> n) & 1) as i32)),
                field.identity());
            if i == randint {field.is_one(&eval)} else {field.is_zero(&eval)}
        }));

        assert!(polyring.appearing_indeterminates(&eq).into_iter().all(|(_, exp)| exp == 1));

        let randpoint = gen_random(&field, &mut rng, N);
        assert_el_eq!(field,
            polyring.evaluate(&eq, (0..randpoint.len()).map_fn(|i| randpoint[i]), field.identity()),
            mb.evaluate(&randpoint)
        );
    }

    #[test]
    fn test_multilinear_basis_evals() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let polyring = MultivariatePolyRingImpl::new(field.clone(), N);

        let z = gen_random(&field, &mut rng, N);

        let mb = MultilinearBasis::new(&field, &z);
        let eq = mb.polynomial(&polyring);
        let evals_table = mb.evals(&field.one());
        let mbe = MultilinearBasisIter::from_basis(mb);

        assert!((0..(1 << N)).zip(evals_table.iter().zip(mbe)).all(|(i, (e, ef))| {
            let eval = polyring.evaluate(&eq,
                (0..N).map_fn(|n| field.int_hom().map(((i >> n) & 1) as i32)),
                field.identity());
            field.eq_el(&e, &eval) && field.eq_el(&ef, &eval)
        }));
    }

    #[test]
    fn test_multilinear_basis_table() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let z = gen_random(&field, &mut rng, 4);
        let table = MultilinearBasis::new(&field, &z).evals(&field.one());
        assert!((0..16).all(|b| field.eq_el(&table[b], &MultilinearBasis::new(&field, &z)
            .evaluate_athc(bits_from_int(b, 4).collect()))));
        assert!(MultilinearBasis::new(&field, &[]).evals(&field.one()).len() == 1);
    }

    #[test]
    fn test_evaluate_at_fromevals() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let coeffs = gen_random(&field, &mut rng, 1 << N);
        let evals = coeffs_to_evals(&field, N, &coeffs);

        // also at points with zero and one entries
        let mut at = gen_random(&field, &mut rng, N);
        for _ in 0..2 {
            for k in 1..=N {
                let folded = evaluate_at_fromevals(&field, N, &at[(N - k)..], &evals);
                let mut inplace = evals.iter().map(|el| field.clone_el(el)).collect::<Vec<_>>();
                evaluate_at_fromevals_inplace(&field, N, &at[(N - k)..], &mut inplace);
                let mut expected = evaluate_at_fromcoeff(&field, N, &at[(N - k)..], &coeffs);
                coeffs_to_evals_inplace(&field, N - k, &mut expected);
                assert!(folded.len() == 1 << (N - k));
                assert!(folded.iter().zip(inplace.iter()).zip(expected.iter()).all(|((l, i), r)|
                    field.eq_el(l, r) && field.eq_el(i, r)));
            }
            at[1] = field.zero();
            at[3] = field.one();
        }
        assert!(evaluate_at_fromevals(&field, N, &[], &evals).iter().zip(evals.iter()).all(|(l, r)|
            field.eq_el(l, r)));
    }

    #[test]
    fn test_eq_scalar_pairs() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 6;
        let r = gen_random(&field, &mut rng, N);
        let mut z = gen_random(&field, &mut rng, N);
        for _ in 0..2 {
            let eq = MultilinearBasis::new(&field, &z);
            for k in 0..=N {
                let challs = &r[k..];
                let pairs = eq.scalar_pairs(challs).collect::<Vec<_>>();
                let expected = scalar_pairs_from_table(&eq, challs).collect::<Vec<_>>();
                assert!(pairs.len() == 1 << k.saturating_sub(1) && pairs.len() == expected.len());
                assert!(pairs.iter().zip(expected.iter()).all(|((pz, po), (ez, eo))|
                    field.eq_el(pz, ez) && field.eq_el(po, eo)));
            }
            z[0] = field.zero();
            z[2] = field.one();
        }
    }

    #[test]
    fn test_multilinear_weights() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let N = 5;
        let z = gen_random(&field, &mut rng, N);
        let r = gen_random(&field, &mut rng, N);
        let scalar = gen_random(&field, &mut rng, 1).pop().unwrap();
        let eq = MultilinearBasis::new(&field, &z);
        let table = eq.evals(&field.one());
        let dense = MultilinearBasisEvals::new(&field, &table);

        assert!(eq.evals(&scalar).iter().zip(dense.evals(&scalar).iter()).all(|(l, r)|
            field.eq_el(l, r)));
        for k in 0..=N {
            let peq = eq.evaluate_partial(&r[k..]);
            let pdense = dense.evaluate_partial(&r[k..]);
            assert!(peq.len() == 1 << k);
            assert!(peq.iter().zip(pdense.iter()).all(|(l, r)| field.eq_el(l, r)));
        }

        // 2 eq_z + scalar dense
        let weights: [(&dyn MultilinearWeight<_>, _); 2] = [(&eq, field.int_hom().map(2)),
            (&dense, field.clone_el(&scalar))];
        let combined = combine_weights_partial(&field, &weights, &r[2..]);
        let factor = field.add_ref_snd(field.int_hom().map(2), &scalar);
        assert!(combined.iter().zip(eq.evaluate_partial(&r[2..])).all(|(l, r)|
            field.eq_el(l, &field.mul_ref(&r, &factor))));
    }
}
