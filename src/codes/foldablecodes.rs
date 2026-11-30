use tracing::instrument;

use feanor_math::algorithms::linsolve::LinSolveRing;
use feanor_math::ring::{RingStore, El};
use feanor_math::rings::finite::{FiniteRing, FiniteRingStore};

use crate::util::{batch_invert, gen_vector, matmul::MatrixMul};
use crate::codes::{LinearCode, RScode};


pub trait FoldableCode {

    type R: RingStore;
    type C: LinearCode<R = Self::R>;

    fn ring(&self) -> &Self::R;
    fn d(&self) -> usize;
    fn k0(&self) -> usize;
    fn c(&self) -> usize;
    fn k(&self, d: usize) -> usize {self.k0()*(1 << d)}
    fn n(&self, d: usize) -> usize {self.c()*self.k(d)}
    fn t(&self, d: usize) -> impl Iterator<Item = &El<Self::R>>;
    // precomputed 1/(2*t_i), matching t(d) elementwise
    fn inv2t(&self, d: usize) -> impl Iterator<Item = &El<Self::R>>;
    fn G0code(&self) -> &Self::C;

    // the point at which position i of the level-d codeword of p evaluates p, i.e.
    // encode(coeffs)[i] = p(query_point(d, i)) for the multilinear p with coefficients coeffs, with
    // the log k0 variables of the base code first. Position i of level l + 1 is l_i ± t_i r_i, so
    // the variable of that level is ±t(l)[i mod n(l)]. For k0 > 1, G0code must be a Reed–Solomon
    // code in the monomial basis (LinearCode::is_RS), whose row i is (1, s_i, .., s_i^(k0 - 1)),
    // i.e. pow(s_i, log k0)
    // NOTE: this could be precomputed somewhat, not sure how hot this method is
    fn query_point(&self, d: usize, i: usize) -> Vec<El<Self::R>> {
        assert!(i < self.n(d));
        let ring = self.ring();
        let logk0 = self.k0().ilog2() as usize;
        let mut i = i;
        let mut high = Vec::with_capacity(d);
        for l in (0..d).rev() {
            let half = self.n(l);
            let tl = ring.clone_el(self.t(l).nth(i % half).unwrap());
            high.push(if i >= half { ring.negate(tl) } else { tl });
            i %= half;
        }
        let mut point = Vec::with_capacity(logk0 + d);
        if logk0 > 0 {
            assert!(self.G0code().is_RS(), "query_point needs a Reed–Solomon base code for k0 > 1");
            let mut s = ring.clone_el(self.G0code().generator().get(i, 1));
            for _ in 0..logk0 {
                point.push(ring.clone_el(&s));
                s = ring.pow(s, 2);
            }
        }
        point.extend(high.into_iter().rev());
        point
    }

    fn check_invariants(&self) {
        assert!((0..self.d()).all(|dind| self.t(dind).count() == self.n(dind)));
        assert!((0..self.d()).all(|dind| self.inv2t(dind).count() == self.n(dind)));
        assert!(self.n(0) == self.G0code().generator().rows());
        assert!(self.k(0) == self.G0code().generator().columns());
    }

    fn encode(&self, input: &[El<Self::R>]) -> Vec<El<Self::R>>
    {
        self.check_invariants();
        assert!(input.len() % self.k0() == 0);
        assert!((input.len() / self.k0()).is_power_of_two());

        let d = (input.len() / self.k0()).ilog2() as usize;
        let output_len = self.c()*input.len();

        // TODO: can be better using feanor-math VectorViews?
        let mut res = gen_vector::<El<Self::R>>(|| self.ring().zero(), output_len);
        
        // encode into res using the G0 matrix
        res.chunks_exact_mut(self.n(0)).zip(input.chunks_exact(self.k0())).for_each(
            |(out, inp)| out.iter_mut().zip(self.G0code().encode(inp)).for_each(|(o, i)| *o = i));

        if d == 0 {
            return res;
        }

        let mut ws = gen_vector::<El<Self::R>>(|| self.ring().zero(), output_len / 2);
       
        for dind in 0..d {

            let chunksize = self.n(dind);

            // compute rt and store in the workspace
            ws.chunks_exact_mut(chunksize)
                .zip(res.chunks_exact(chunksize).skip(1).step_by(2)).for_each(|(ws, r)|
                    ws.iter_mut().zip(r.iter().zip(self.t(dind))).for_each(
                    |(wsi, (ri, ti))| *wsi = self.ring().mul_ref(ri, ti)));

            // add rt to all left parts and subtract it from all right parts
            res.chunks_exact_mut(chunksize*2).zip(ws.chunks_exact(chunksize)).for_each(|(lr, rt)| {
                let (l, r) = lr.split_at_mut(chunksize);
                rt.iter().zip(l.iter_mut().zip(r.iter_mut())).for_each(|(rti, (li, ri))| {
                    *ri = self.ring().sub_ref(li, rti);
                    self.ring().add_assign_ref(li, rti);
                });
            });
        }
        res
    }

}

pub struct RSFoldableCode<'a, R: RingStore<Type: LinSolveRing>> {
    G0code: RScode<'a, R>,
    d: Option<usize>,
    t: Vec<Vec<El<R>>>,
    inv2t: Vec<Vec<El<R>>>
}

impl<'a, R> RSFoldableCode<'a, R> 
    where R: RingStore<Type: LinSolveRing + FiniteRing>
{
    #[instrument(skip_all)]
    pub fn new(ring: &'a R, k0: usize, c: usize, d: Option<usize>) -> Self {

        let G0code = RScode::new(ring, k0, k0*c);

        if let Some(d) = d {
            let t = Self::construct_t(d, &G0code);
            Self::from_code(G0code, t)
        } else {
            Self { G0code, d: None, t: Vec::new(), inv2t: Vec::new() }
        }
    }

    pub fn construct_t(d: usize, G0code: &RScode<'a, R>) -> Vec<Vec<El<R>>> {
        let mut t: Vec<Vec<El<R>>> = Vec::with_capacity(d);
        (0..d).for_each(|dind| t.push(gen_vector::<El<R>>(|| {
                let mut el = G0code.ring().random_element(rand::random::<u64>);
                while G0code.ring().is_zero(&el) {
                    el = G0code.ring().random_element(rand::random::<u64>);
                }
                el
            }, G0code.generator().rows()*(1 << dind))
        ));
        t
    }
}

impl<'a, R> RSFoldableCode<'a, R> 
    where R: RingStore<Type: LinSolveRing>
{
    // the foldable code with the base code G0code and the vectors t, where t[dind] has n(dind)
    // entries
    pub fn from_code(G0code: RScode<'a, R>, t: Vec<Vec<El<R>>>) -> Self {
        let n0 = G0code.generator().rows();
        let d = t.len();
        assert!((0..d).all(|dind| t[dind].len() == n0 << dind));
        let inv2t = Self::construct_inv2t(G0code.ring(), &t);

        Self {
            G0code,
            d: Some(d),
            t,
            inv2t
        }
    }

    pub fn from(ring: &'a R, k0: usize, c: usize, t: Vec<Vec<El<R>>>) -> Self {
        Self::from_code(RScode::new(ring, k0, k0*c), t)
    }

    // the Reed–Solomon code of dimension k0 2^d on the subgroup generated by omega, a primitive
    // (c k0 2^d)-th root of unity, as a foldable code: level dind + 1 is the code on the subgroup
    // generated by w = omega^(2^(d - dind - 1)), whose positions i and i + n(dind) are w^i and
    // -w^i, so t(dind) holds w^i for i < n(dind), and G0 evaluates on the subgroup generated by
    // omega^(2^d). Position i of the top level then evaluates p at query_point(d, i), which is
    // pow(omega^i, log k0 + d) up to the order of the variables, so this is RS[F, <omega>, log k0 + d]
    pub fn new_smooth(ring: &'a R, k0: usize, c: usize, d: usize, omega: &El<R>) -> Self {
        assert!(k0.is_power_of_two() && c.is_power_of_two());
        let n0 = c*k0;
        let sq = |el: &El<R>, e: usize| (0..e).fold(ring.clone_el(el), |acc, _| ring.pow(acc, 2));
        let powers = |w: &El<R>, len: usize| (0..len).scan(ring.one(), |acc, _| {
            let res = ring.clone_el(acc);
            ring.mul_assign_ref(acc, w);
            Some(res)
        }).collect::<Vec<_>>();
        let logn = (n0 << d).ilog2() as usize;
        assert!(ring.is_one(&sq(omega, logn)) && (logn == 0 || !ring.is_one(&sq(omega, logn - 1))),
            "omega must be a primitive (c k0 2^d)-th root of unity");

        let t = (0..d).map(|dind| powers(&sq(omega, d - dind - 1), n0 << dind)).collect::<Vec<_>>();
        Self::from_code(RScode::from_domain(ring, k0, powers(&sq(omega, d), n0)), t)
    }

    // computes 1/(2*t_i) for all t vectors, using a single batch inversion
    pub fn construct_inv2t(ring: &R, t: &[Vec<El<R>>]) -> Vec<Vec<El<R>>> {
        let twot: Vec<_> = t.iter().flatten().map(|ti| ring.add_ref(ti, ti)).collect();
        let mut inv = batch_invert(ring, &twot).expect("2*t_i must be invertible").into_iter();
        t.iter().map(|tvec| inv.by_ref().take(tvec.len()).collect()).collect()
    }
}

impl<'a, Rg: RingStore<Type: LinSolveRing>> FoldableCode for RSFoldableCode<'a, Rg> {

    type R = Rg;
    type C = RScode<'a, Rg>;

    fn ring(&self) -> &Rg {
        self.G0code().ring()
    }

    fn d(&self) -> usize {
        self.d.unwrap()
    }

    fn k0(&self) -> usize {
        self.G0code.generator().columns()
    }

    fn c(&self) -> usize {
        self.G0code.generator().rows() / self.k0()
    }

    fn t(&self, d: usize) -> impl Iterator<Item = &El<Self::R>> {
        self.t[d].iter()
    }

    fn inv2t(&self, d: usize) -> impl Iterator<Item = &El<Self::R>> {
        self.inv2t[d].iter()
    }

    fn G0code(&self) -> &RScode<'a, Rg> {
        &self.G0code
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use feanor_math::ring::RingBase;
    use feanor_math::rings::zn::ZnRingStore;
    use feanor_math::rings::zn::zn_64::Zn;
    use feanor_math::field::FieldStore;

    use feanor_math::rings::field::AsField;
    use feanor_math::algorithms::unity_root::get_prim_root_of_unity_pow2;

    use crate::util::gen_random;
    use crate::multilinear::evaluate_at_fromcoeff;

    #[test]
    fn test_myfoldablecode_basics() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let k0 = 5;
        let c = 2;
        let d = 1; 
        let mfc = RSFoldableCode::new(&field, k0, c, Some(d));

        let mut input = gen_random(&field, &mut rng, mfc.k(0));
        let input1 = gen_random(&field, &mut rng, mfc.k(0));

        input.extend(input1);

        let t = mfc.t(0).collect::<Vec<_>>();
        let Gl = mfc.G0code().encode(&input[..mfc.k(0)]);
        let Gr = mfc.G0code().encode(&input[mfc.k(0)..]);

        let code = mfc.encode(&input);

        assert!((0..mfc.n(0)).all(|i| {
            let Grt = field.mul_ref(t[i], &Gr[i]);
            field.eq_el(&code[i], &field.add_ref(&Gl[i], &Grt)) && 
            field.eq_el(&code[i + mfc.n(0)], &field.sub_ref_fst(&Gl[i], Grt))
        }));
    }

    #[test]
    fn test_myfoldablecode_linearity() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let k0 = 5;
        let c = 2;
        let d = 2; 
        let mfc = RSFoldableCode::new(&field, k0, c, Some(d));
        let t = mfc.t(d-1).collect::<Vec<_>>();

        let mut inp1 = gen_random(&field, &mut rng, mfc.k(d-1));
        let code1 = mfc.encode(&inp1);

        let inp2 = gen_random(&field, &mut rng, mfc.k(d-1));
        let code2 = mfc.encode(&inp2);

        inp1.extend(inp2);
        let code = mfc.encode(&inp1);

        assert!((0..mfc.n(d-1)).all(|i| {
            let tmp = field.mul_ref(&code2[i], t[i]);
            field.eq_el(&code[i], &field.add_ref(&code1[i], &tmp)) &&
            field.eq_el(&code[i + mfc.n(d-1)], &field.sub_ref_fst(&code1[i], tmp))
        }));
    }

    #[test]
    fn test_myfoldablecode_foldability() {

        let field = Zn::new(65537).as_field().ok().unwrap();
        let mut rng = rand::rng();

        let k0 = 5;
        let c = 2;
        let d = 2; 
        let mfc = RSFoldableCode::new(&field, k0, c, Some(d));

        let inp = gen_random(&field, &mut rng, mfc.k(d));

        let code = mfc.encode(&inp);

        let chall = field.random_element(rand::random::<u64>);

        let d = mfc.d();

        let foldedinp = (0..mfc.k(d-1)).map(|i| {
            field.add_ref_fst(
                &inp[i],
                field.mul_ref(&inp[i + mfc.k(d-1)], &chall)
            )
        }).collect::<Vec<_>>();

        let foldedcode = mfc.t(d-1).enumerate().map(|(i, ti)| {
            let mut tmpleft = field.add_ref(&chall, ti);
            let mut tmpright = field.sub_ref(ti, &chall);
            field.mul_assign_ref(&mut tmpleft, &code[i]);
            field.mul_assign_ref(&mut tmpright, &code[i + mfc.n(d-1)]);
            field.div(
                &field.add(tmpleft, tmpright),
                &field.get_ring().mul_int_ref(ti, 2)
            )
        }).collect::<Vec<_>>();

        let foldedcode2 = mfc.encode(&foldedinp);

        assert!((0..mfc.n(d-1)).all(|i| field.eq_el(&foldedcode[i], &foldedcode2[i])));
    }

    // every position of every level evaluates the polynomial at query_point
    fn check_query_point<FC: FoldableCode<R = AsField<Zn>>>(field: &AsField<Zn>, fc: &FC) {
        let mut rng = rand::rng();
        let logk0 = fc.k0().ilog2() as usize;
        for d in 0..=fc.d() {
            let coeffs = gen_random(field, &mut rng, fc.k(d));
            let code = fc.encode(&coeffs);
            assert!((0..fc.n(d)).all(|i| {
                let point = fc.query_point(d, i);
                let eval = if logk0 + d == 0 { field.clone_el(&coeffs[0]) } else {
                    evaluate_at_fromcoeff(field, logk0 + d, &point, &coeffs).pop().unwrap()
                };
                field.eq_el(&code[i], &eval)
            }));
        }
    }

    #[test]
    fn test_query_point() {
        let field = Zn::new(65537).as_field().ok().unwrap();
        let d = 3;
        for (k0, c) in [(1, 2), (2, 2), (4, 4)] {
            check_query_point(&field, &RSFoldableCode::new(&field, k0, c, Some(d)));

            let logn = (c*k0 << d).ilog2() as usize;
            let omega = get_prim_root_of_unity_pow2(&field, logn).unwrap();
            let rs = RSFoldableCode::new_smooth(&field, k0, c, d, &omega);
            check_query_point(&field, &rs);
            // the smooth code is RS: position i evaluates at pow(omega^i), with the variable of
            // the top level getting omega^i and every lower variable the square of the one above
            // it (the base variables in increasing order)
            assert!((0..rs.n(d)).all(|i| {
                let mut point = rs.query_point(d, i);
                point[..(k0.ilog2() as usize)].reverse();
                let x = point.pop().unwrap();
                field.eq_el(&x, &field.pow(field.clone_el(&omega), i)) &&
                    point.iter().rev().fold((true, x), |(ok, prev), el|
                        (ok && field.eq_el(el, &field.pow(prev, 2)), field.clone_el(el))).0
            }));
        }
    }

}

