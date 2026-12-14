r"""

Additive and multiplicative theta lifts for lattices split
by a rational hyperbolic plane

AUTHORS:

- Brandon Williams

"""

# ****************************************************************************
#       Copyright (C) 2020-2025 Brandon Williams
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#                  https://www.gnu.org/licenses/
# ****************************************************************************

import cypari2

import math

from .weilrep import WeilRep
from .weilrep_modular_forms_class import WeilRepModularForm

from re import sub

from sage.arith.functions import lcm
from sage.arith.misc import bernoulli, divisors, GCD, is_prime, is_square, kronecker_symbol, prime_divisors, sigma, XGCD
from sage.arith.srange import srange
from sage.combinat.combinat import bernoulli_polynomial
from sage.functions.gamma import gamma
from sage.functions.log import exp, log
from sage.functions.other import ceil, factorial, floor, frac
from sage.functions.transcendental import zeta
from sage.matrix.constructor import matrix
from sage.matrix.special import block_diagonal_matrix, identity_matrix
from sage.misc.functional import denominator, isqrt
from sage.misc.misc_c import prod
from sage.modular.arithgroup.congroup_gamma0 import Gamma0_constructor
from sage.modular.arithgroup.congroup_gamma1 import Gamma1_constructor
from sage.arith.misc import euler_phi
from sage.modular.modform.constructor import ModularForms
from sage.modular.modform.eis_series import eisenstein_series_qexp
from sage.modules.free_module_element import vector
from sage.quadratic_forms.quadratic_form import QuadraticForm
from sage.rings.big_oh import O
from sage.rings.fraction_field import FractionField
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.laurent_series_ring import LaurentSeriesRing
from sage.rings.number_field.number_field import CyclotomicField
from sage.rings.polynomial.laurent_polynomial_ring import LaurentPolynomialRing
from sage.rings.polynomial.polynomial_ring import polygen
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.power_series_ring import PowerSeriesRing
from sage.rings.rational_field import QQ
from sage.symbolic.constants import pi

from .eisenstein_series import quadratic_L_function__correct, twoadic_classify, twoadic_jordan_blocks, twonf_with_change_vars
from .lifts import OrthogonalModularForm, OrthogonalModularForms

sage_one_half = Integer(1) / 2
sage_three_half = Integer(3) / 2

pari = cypari2.Pari()
PariError = cypari2.PariError


class OrthogonalModularFormsLorentzian(OrthogonalModularForms):
    r"""
    This class represents orthogonal modular forms for a Lorentzian lattice.

    (If the lattice is L and H is the hyperbolic plane then these are automorphic forms
    on the symmetric domain for L+H.)

    Can be called simply with OrthogonalModularForms(w), where
    - ``w`` -- a WeilRep instance, or a Gram matrix

    WARNING: the Gram matrix must have a strictly negative upper-left-most entry!
    We always choose (1, 0, ...) as a basis of the negative cone of our lattice!
    """

    def input_wt(self):
        return 1 - self.nvars() / 2

    def nvars(self):
        return Integer(self.weilrep()._lorentz_gram_matrix().nrows())

    def volume(self):
        r"""
        Compute the Hirzebruch--Mumford volume of the orthogonal group.
        """
        rank = self.nvars() + 2
        w = self.weilrep()
        if w.is_lorentzian():
            q = (w.dual() + II(1)).quadratic_form()
            g = 1
        else:
            q = w.dual().quadratic_form()
            a, k = w.dual().genus()._proper_spinor_kernel()
            g = ZZ(len(a)) / ZZ(len(k))
        d = w.discriminant()
        if rank % 2:
            u = prod(zeta(2*i) for i in srange(1, (rank + 1) // 2))
        else:
            if rank % 4:
                d = -d
            #u = (~quadratic_L_function__correct(rank // 2, d) * prod(zeta(2*i) for i in srange(1, rank // 2 + 1)))
            u = (quadratic_L_function__correct(rank // 2, d) * prod(zeta(2*i) for i in srange(1, rank // 2)))
        alpha = 1

        def _P(p, m):
            p = ZZ(p)
            return prod((1 - p**(-2*i)) for i in srange(1, m + 1))

        zero = QuadraticForm(matrix([]))
        for p in prime_divisors(2 * d):
            if p != 2:
                x = q.jordan_blocks_by_scale_and_unimodular(p)
            else:
                x = twoadic_jordan_blocks(twonf_with_change_vars(q.matrix())[0])
            x0 = [y[0] for y in x]
            y = []
            for j in range(x[-1][0] + 1):
                try:
                    i = x0.index(j)
                    y.append(x[i])
                except ValueError:
                    y.append((j, zero))
            x = y
            dim = []
            e = []
            P = []
            Q = []
            parity = []
            for j, ell in x:
                ell_dim = ell.dim()
                dim.append(ell_dim)
                if p == 2:
                    h = twoadic_classify(ell)
                    half_rank = h[1] + h[2]
                    parity.append(bool(len(h[0])))
                    P.append(_P(2, half_rank))
                    if len(h[0]) < 2 or (len(h[0]) == 2 and h[0][0] % 4 != h[0][1] % 4):
                        if (j == 0 or j > 0 and not parity[j - 1]) and (j == len(x)-1 or j < len(x)-1 and not twoadic_classify(x[j + 1][1])[0]):
                            chi = (-1) ** h[1]
                            e.append(((1 + chi * ZZ(2)**(-half_rank)) / 2)**(-1))
                        else:
                            e.append(2)
                    else:
                        e.append(2)
                    if j:
                        if parity[j - 1]:
                            Q.append(dim[-1] + parity[-1])
                else:
                    if ell_dim % 2 or not ell_dim:
                        e.append(1)
                    else:
                        chi = kronecker_symbol(ell.det() * (-1)**(ell_dim // 2), p)
                        e.append(1 / (1 + chi * p**(-ell_dim // 2)))
                    P.append(_P(p, ell_dim // 2))
            w = sum(j * n * ((n + 1) / 2 + sum(dim[k] for k in range(j+1, len(dim)))) for j, n in enumerate(dim))
            if p == 2 and parity[-1]:
                Q.append(ell_dim)
            if p == 2:
                N = rank - 1 - sum(Q)
            else:
                N = len([x for x in dim if x]) - 1
            alpha *= (prod(P) * prod(e) * ZZ(2)**N * p**(w) / _P(p, rank // 2))
            if not rank % 2:
                alpha *= (1 - p**(-rank)) / (1 - kronecker_symbol(d, p) * p**(-rank//2))
        return 2 * u * abs(d)**((rank + 1) / 2) * prod(pi**(-k/2) * gamma(k/2) for k in srange(1, rank+1)) / (g * alpha)

    def dimension_main_term(self):
        r"""
        Compute the asymptotic value of dim M_k(O^+(L)) as k becomes large.
        """
        k = polygen(QQ, 'k')
        vol = self.volume()
        n = self.nvars()
        return 2 * (2 - n % 2) * vol * k**n / factorial(n)


class OrthogonalModularFormLorentzian(OrthogonalModularForm):
    r"""
    This class represents modular forms on the type IV domain attached to a lattice of the form L + II_{1, 1}(N), where L is Lorentzian.
    """

    def __repr__(self):
        r"""
        Various string representations, depending on the parameter 'qexp_representation'
        """
        try:
            return self.__string
        except AttributeError:
            d = self.scale()
            try:
                h = self.fourier_expansion()
            except TypeError as t:
                if self.qexp_representation() == 'shimura':
                    h = self.true_fourier_expansion()
                    return str(h).replace('t', 'q')
                raise t

            def m(obj):
                m1, m2 = obj.span()
                obj_s = obj.string[m1:m2]
                x = obj_s[0]
                if x == '^':
                    u = Integer(obj_s[1:]) / d
                    if u.is_integer():
                        if u == 1:
                            return ''
                        return '^%d' % u
                    return '^(%s)' % u
                return (x, obj_s)[x == '_'] + '^(%s)' % (Integer(1)/d)
            _m = lambda s: sub(r'\^-?\d+|(?<!O\(|\, )(\_\d+|q|s|(?<!e)t|x)(?!\^)', m, s)
            if self.qexp_representation() == 'shimura':
                s = sub(r'(?<!e)t', 'q', str(h))  # two passes?
                if d == 1:
                    self.__string = s
                    return s
                else:
                    self.__string = _m(s)
                    return self.__string
            elif self.has_fourier_jacobi_representation():
                S = self.gram_matrix()
                f = self._q_s_expansion()
                v = self._q_s_valuation()
                if v:
                    qd = f.dict()

                    def c(x, a, b):
                        if not (a or b):
                            return str(x)
                        t = ''
                        u = ''
                        if x == -1:
                            t = '-'
                        elif x in QQ:
                            if x != 1:
                                t = str(x)+'*'
                        else:
                            t = '(%s)*' % x
                        if a:
                            u = 'q^%s' % a
                            if b:
                                u += '*s^%s' % b
                        elif b:
                            u = 's^%s' % b
                        u = u.replace('(', '').replace(')', '')
                        return t+u
                    s = ' + '.join(c(x, a+v, b+v) for (a, b), x in qd.items()).replace('+ -', '- ')
                else:
                    s = str(f)
                if not self._base_ring_is_laurent_polynomial_ring():  # represent 'r'-terms as Laurent polynomials if possible
                    n = self.nvars() - 2
                    r = LaurentPolynomialRing(QQ, [f'r_{i}' for i in range(n)])

                    def _a(obj):
                        obj_s = obj.string[slice(*obj.span())]
                        j = 1
                        if obj_s[:2] == '((':
                            obj_s = obj_s[1:]
                            j = 2
                        i = obj_s.index(')/')
                        return '('*j + str(r(obj_s[:(i+1)]) / r(obj_s[i+2:])) + ')'*j
                    s = sub(r'\([^()]*?\)\/((\((r_\d*(\^\d*)?\*?)+\))|(r_\d*(\^\d*)?\*?)+)', _a, s)
                if v:
                    s = s.replace('q^0*', '').replace('s^0', '').replace('* ', ' ')
                    s = s.replace('q^1', 'q').replace('s^1', 's')
                    s = s + ' + O(q, s)^%s' % (d * (self.precision() + v))
                self.__string = s
                d = self.__q_s_scale
                qs = len(f.parent().gens()) - 1
                if not qs:
                    self.__string = sub(r'O\(q.*\)', lambda x: 'O(q, s)%s' % x.string[slice(*x.span())][3:-1], self.__string)
                self.__string = self.__string.replace('((', '(')
                self.__string = self.__string.replace('))', ')')
                if d != 1:
                    self.__string = _m(self.__string)
                if self.nvars() == 3:
                    self.__string = self.__string.replace('r_0', 'r')
                return self.__string
            else:
                if d == 1:
                    self.__string = str(h)
                else:
                    self.__string = _m(str(h))
                return self.__string

    def fourier_expansion(self):
        r"""
        Return self's Fourier expansion, as a power series in 'q','s' if available, otherwise as a power series in 't','x'.
        """
        try:
            return self._q_s_expansion()
        except NotImplementedError:
            return self.true_fourier_expansion()

    def fourier_jacobi(self):
        r"""
        Return self's Fourier--Jacobi coefficients as a list.
        """
        from .jacobi_lvl import JacobiFormWithLevel
        if not self.has_fourier_jacobi_representation():
            raise ValueError("This is not a Fourier--Jacobi series.")
        try:
            return self.__fourier_jacobi
        except AttributeError:
            pass
        S = self.gram_matrix()
        nrows = S.nrows() - 2
        w = self.weilrep()
        try:
            N2 = w._N2()
            nrows -= 2
        except AttributeError:
            N2 = 1
        if nrows:
            rb = LaurentPolynomialRing(QQ, [f'w_{i}' for i in range(nrows)])
            if not self._base_ring_is_laurent_polynomial_ring():
                rb = FractionField(rb)
        else:
            rb = QQ
        z = rb.gens()[0]
        r, q = PowerSeriesRing(rb, 'q').objgen()
        k = self.weight()
        N = w._N()
        scale = self.scale()
        N = lcm([N, N2, scale])
        d = N2 / lcm(N2, scale)
        S = w._pos_def_gram_matrix()
        if scale != 1:
            prec = self.precision()
            floor_prec = floor(prec)
            if prec in ZZ:
                floor_prec -= 1
            L = [O(q ** (floor_prec - n)) for n in range(floor_prec)]
            coeffs = self.qs_coefficients()
            for x, y in coeffs.items():
                a = x[0]
                c = x[2]
                b = x[1:-1]
                wscale = 1
                if any(u not in ZZ for u in b):
                    b = [e + e for e in b]
                    wscale = 2
                if nrows > 1:
                    u = rb.monomial(*b)
                elif nrows:
                    u = z**(b[0])
                else:
                    u = 1
                L[floor(c)] += (q ** floor(a)) * u * y
            qshift = frac(c)
            self.__fourier_jacobi = [JacobiFormWithLevel(k, N, n * S, j, w_scale=scale, q_scale=d) for n, j in enumerate(L)]
            return self.__fourier_jacobi
        f = self.fourier_expansion()
        r_old = f.parent()
        s = r_old.gens()[1]
        prec = self.precision()
        f = f.polynomial()
        self.__fourier_jacobi = [JacobiFormWithLevel(k, N, n * S, r({x[0]: rb(y) for x, y in f.coefficient({s: n}).dict().items()}).add_bigoh(prec - n), w_scale=scale, q_scale=d) for n in range(prec)]
        return self.__fourier_jacobi

    def has_fourier_jacobi_representation(self):
        s = self.qexp_representation()
        if s == 'PD+II':
            return True
        if s is None:
            return False
        if len(s) == 3:
            if s[0] == 'hermite' or s[0] == 'siegel':
                return True
        elif s == 'shimura':
            return True
        return False

    def nvars(self):
        r"""
        Return the number of variables in self's Fourier development.
        """
        try:
            return self.__nvars
        except AttributeError:
            w = self.weilrep()
            S = w.gram_matrix()
            N = S.nrows()
            if w.is_lorentzian():
                return Integer(N)
            else:
                return Integer(N - 2)

    def pullback(self, *v, new_prec=None):
        r"""
        Compute the restriction of self to a sublattice.
        """
        from .positive_definite import WeilRepPositiveDefinitePlusII
        try:
            P = matrix(ZZ, v)
        except TypeError:
            v = v[0]
            P = matrix(ZZ, v)
        prec = self.precision()
        scale = self.scale()
        S = self.gram_matrix()
        w = self.weilrep()
        if isinstance(w, WeilRepPositiveDefinitePlusII):
            A = identity_matrix(S.nrows())
            A[0, -1] = -1
            S = A * S * A.transpose()
            P = P * A.inverse()
            w = WeilRep(S)
        w_new = WeilRep(P * S * P.transpose())
        d = self.true_coefficients()
        A = w.change_of_basis_matrix()
        A_inv = A.inverse()
        B = w_new.change_of_basis_matrix()
        C = w.orthogonalized_gram_matrix()
        c = -C[0, 0]
        S1 = C[1:, 1:]
        H = B * P * A_inv
        a = H[0, 0]
        if a < 0:
            H = -H
            a = -a
        if new_prec is None:
            v = vector(H[0, 1:])
            try:
                new_prec = floor(prec * (a - (v*v) * math.sqrt(c / (v * S1 * v))))
            except ZeroDivisionError:
                new_prec = floor(prec * a)
        nrows = w_new.gram_matrix().nrows()
        N = w._N()
        if N <= 2:
            K = QQ
            if N == 1:
                zeta = Integer(1)
            else:
                zeta = -Integer(1)
        else:
            K = CyclotomicField(N, 'mu%d' % N)
            zeta, = K.gens()
        if nrows > 1:
            if nrows > 2:
                rb = LaurentPolynomialRing(K, [f'r_{i}' for i in range(nrows - 2)])
            else:
                rb = K
            rb_x, x = LaurentPolynomialRing(rb, 'x').objgen()
        else:
            rb_x = K
            x = 1
        r, t = PowerSeriesRing(rb_x, 't').objgen()
        f = r(0).add_bigoh(new_prec)
        for _v, n in d.items():
            v = H * vector(_v) * scale
            a = v[0]
            if a < new_prec:
                m = 1
                if nrows > 1:
                    b = -v[1]
                    if nrows > 2:
                        c = -vector(v[2:])
                        try:
                            m = rb.monomial(*c)
                        except AttributeError:  # univariate Laurent polynomial ring does not have "monomial"?
                            m = rb.gens()[0] ** c[0]
                    m *= (x ** b)
                m *= (t ** a)
                f += m * n
        return OrthogonalModularForm(self.weight(), w_new, f, scale, vector([0]*nrows))

    def pullback_perp(self, *v, **kwargs):
        r"""
        Compute the pullback of self to the orthogonal complement of a dual lattice vector (or set of dual lattice vectors) 'v'.

        NOTE: 'v' must have positive norm! (or if 'v' is a list of vectors, then it must span a positive-definite subspace with respect to the underlying quadratic form)
        """
        S = self.gram_matrix()
        try:
            z = matrix(QQ, v)
        except TypeError:
            v = v[0]
            z = matrix(QQ, v)
        z *= S
        k = z.transpose().integer_kernel()
        y = matrix(k.basis())
        Q = QuadraticForm(matrix(QQ, y * S * y.transpose()))
        b = True
        N = 0
        while b:
            N -= 1
            try:
                v = Q.solve(N)
                b = any(x not in ZZ for x in v)
            except ArithmeticError:
                pass
            if N < -100000:  # ?!
                raise RuntimeError from None
        x = matrix(ZZ, matrix(ZZ, [v]).transpose().echelon_form(transformation=True)[1].inverse()).transpose() * y
        if 'print_basis' in kwargs.keys():
            s = kwargs.pop('print_basis')
            if s:
                print('pullback to basis:', x.rows())
        return self.pullback(x.rows(), **kwargs)

    def _q_s_expansion(self):
        r"""
        Return our Fourier expansion as a q-s expansion if possible.
        """
        if not self.has_fourier_jacobi_representation():
            raise NotImplementedError
        d = self.scale()
        h = self.true_fourier_expansion()
        try:
            return self.__q_s_exp
        except AttributeError:
            qsval = ZZ(h.valuation()) / 2
            hval = min(0, qsval)
            self.__qs_valuation = 0
            hprec = h.prec()
            if not h:
                q, s = PowerSeriesRing(self.base_ring(), ('q', 's')).gens()
                self.__q_s_exp = O(q**hprec)
                self.__q_s_scale = 1
                self.__q_s_prec = hprec
                return self.__q_s_exp
            elif self.qexp_representation() == 'shimura':
                q, = PowerSeriesRing(QQ, 'q').gens()
                self.__q_s_exp = h(q)
                self.__q_s_scale = 1
                self.__q_s_prec = h.prec()
                return self.__q_s_exp
            v = 0
            if isinstance(h.parent(), LaurentSeriesRing):
                v = ZZ(max(h.valuation(), 0))
                h = h.valuation_zero_part()
            else:
                qsval = 0
            m = ZZ(max(max(x.degree(), -x.valuation()) - i for i, x in enumerate(h.list())))
            if m > 0:
                h = h.shift(m)
                qsval -= m / 2
            else:
                m = 0
                qsval = 0
            self.__qs_valuation = hval
            try:
                q, s = PowerSeriesRing(self.base_ring(), ('q', 's')).gens()
                self.__q_s_exp = sum((q ** (ZZ(i + v - n) / 2)) * (s ** (ZZ(i + v + n) / 2)) * p[n] for i, p in enumerate(h.list()) for n in p.exponents()).O(h.prec() + v)
            except ValueError:
                mapdict = {u: u*u for u in self.base_ring().base_ring().gens()}
                hprec += hprec
                d += d
                self.__q_s_exp = sum((q ** ((i + v - n))) * (s ** (i + v + n)) * p.coefficients()[j].subs(mapdict) for i, p in enumerate(h.list()) for j, n in enumerate(p.exponents())).O(hprec)
            self.__q_s_scale = d
            self.__q_s_prec = hprec
            return self.__q_s_exp

    def _q_s_valuation(self):
        try:
            return self.__qs_valuation
        except AttributeError:
            _ = self._q_s_expansion()
            return self.__qs_valuation

    # ## other

    def phi(self):
        r"""
        Apply the Siegel Phi operator.

        WARNING: this is only defined for lattices of the form L + II(m) + II(n), where L is positive-definite

        The Siegel Phi operator sets s->0 in self's Fourier--Jacobi expansion. The result is an OrthogonalModularForm on a lattice of signature (2, 1).

        EXAMPLES::

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(matrix([[2, 1], [1, 2]])) + II(2)
            sage: X = m.borcherds_input_Qbasis(1, 10)
            sage: X[1].borcherds_lift().phi()
            q + 8*q^2 + 28*q^3 + 64*q^4 + 126*q^5 + 224*q^6 + O(q^7)

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(matrix([[6]])) + II(3)
            sage: m.eisenstein_series(4, 10).phi()
            1 + 240*q^3 + 2160*q^6 + 6720*q^9 + O(q^10)
        """
        if self.nvars() == 1:
            return self
        elif self.has_fourier_jacobi_representation():
            N = self.gram_matrix()[0, 0]
            f = self.true_fourier_expansion()
            if self._base_ring_is_laurent_polynomial_ring():
                R = PowerSeriesRing(QQ, 't')
            else:
                R = PowerSeriesRing(self.base_ring(), 't')
            prec = f.prec()
            f = R([f[j][-j] for j in range(prec)]).O(prec)
            S = matrix([[N]])
            return OrthogonalModularFormLorentzian(self.weight() / 2, WeilRepLorentzian(S), f, scale=self.scale(), weylvec=vector([self.weyl_vector()[0]]), qexp_representation='shimura')
        return NotImplemented

    def witt(self):
        r"""
        Apply the Witt operator.

        WARNING: this is only defined for lattices of the form L + II(m) + II(n), where L is positive-definite

        The Witt operator sets all r_i to 1 in self's Fourier--Jacobi expansion. The result is an OrthogonalModularForm on a lattice of signature (2, 2).

        EXAMPLES::

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(matrix([[2, 1], [1, 2]])) + II(2)
            sage: X = m.borcherds_input_Qbasis(1/2, 15)
            sage: X[1].borcherds_lift().witt()
            q + 8*q^2 - 16*q*s + 28*q^3 - 128*q^2*s + 112*q*s^2 + 64*q^4 - 448*q^3*s + 896*q^2*s^2 - 448*q*s^3 + 126*q^5 - 1024*q^4*s + 3136*q^3*s^2 - 3584*q^2*s^3 + 1136*q*s^4 + 224*q^6 - 2016*q^5*s + 7168*q^4*s^2 - 12544*q^3*s^3 + 9088*q^2*s^4 - 2016*q*s^5 + 344*q^7 - 3584*q^6*s + 14112*q^5*s^2 - 28672*q^4*s^3 + 31808*q^3*s^4 - 16128*q^2*s^5 + 3136*q*s^6 + O(q, s)^8

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(matrix([[2, 1], [1, 2]])) + II(2)
            sage: m.eisenstein_series(4, 5).witt()
            1 + 240*q^2 + 3840*q*s + 240*s^2 + 30720*q^2*s + 30720*q*s^2 + 2160*q^4 + 107520*q^3*s + 303360*q^2*s^2 + 107520*q*s^3 + 2160*s^4 + O(q, s)^5
        """
        if self.has_fourier_jacobi_representation():
            if self.nvars() == 2:
                return self
            f = self.true_fourier_expansion()
            R = f.base_ring()
            while R != R.base_ring():
                R = R.base_ring()
            a = lambda x: sum(x for _, x in x.dict().items())
            Rx, x = LaurentPolynomialRing(R, 'x').objgen()
            Rt = PowerSeriesRing(Rx, 't')

            def b(z):
                u, v = z.polynomial_construction()
                return Rx(u.map_coefficients(a)) * x**v
            f = Rt(f.map_coefficients(b))
            N = self.gram_matrix()[0, -1]
            S = matrix([[-(N + N), N], [N, 0]])
            return OrthogonalModularFormLorentzian(self.weight(), WeilRepLorentzian(S), f, scale=self.scale(), weylvec=vector([self.weyl_vector()[0], self.weyl_vector()[-1]]), qexp_representation='PD+II')
        return NotImplemented


class WeilRepLorentzian(WeilRep):
    r"""
    WeilRep for Lorentzian lattices. The Gram matrix should have signature (n, 1) for some n (possibly 0). To compute lifts either the top-left entry must be strictly negative or the WeilRep must have been constructed as w + II(N) where w is positive-definite.
    """
    def __init__(self, S, lift_qexp_representation=None):
        self._WeilRep__gram_matrix = S
        self._WeilRep__quadratic_form = QuadraticForm(S)
        self._WeilRep__eisenstein = {}
        self._WeilRep__cusp_forms_basis = {}
        self._WeilRep__modular_forms_basis = {}
        self.lift_qexp_representation = lift_qexp_representation

    def __add__(self, other, _flag=None):
        r"""
        Tensor product of Weil representations.

        If 'other' is a rescaled hyperbolic plane then we rearrange it so that 'other' goes in the first and last coordinates.
        """
        from .weilrep import WeilRep
        ell = self.is_lorentzian()
        if not _flag and isinstance(other, RescaledHyperbolicPlane):
            S = self.gram_matrix()
            n = S.nrows()
            N = other._N()
            S_new = matrix(ZZ, n + 2)
            for i in range(n):
                for j in range(n):
                    S_new[i + 1, j + 1] = S[i, j]
            S_new[0, -1], S_new[-1, 0] = N, N
            if self._is_positive_definite_plus_II():
                from .positive_definite import WeilRepPositiveDefinitePlus2II
                return WeilRepPositiveDefinitePlus2II(S_new, self._pos_def_gram_matrix(), self._N(), N, lift_qexp_representation=self.lift_qexp_representation)
            return WeilRepLorentzianPlusII(S_new, S, N, lift_qexp_representation=self.lift_qexp_representation)
        elif isinstance(other, WeilRep):
            if not other:
                return self
            if not self:
                return other
            return WeilRep(block_diagonal_matrix([self.gram_matrix(), other.gram_matrix()], subdivide=False))
        return NotImplemented

    def __radd__(self, other, **kwargs):
        return other.__add__(self, **kwargs)

    def change_of_basis_matrix(self):
        r"""
        Computes a change-of-basis matrix that splits our lattice (over QQ) in the form <-b> + L_0 where L_0 is positive-definite and b > 0.

        This matrix is generally not invertible over ZZ.

        OUTPUT: a matrix a \in ZZ for which a * S * a.transpose() consists of a positive-definite upper-left block and a negative-definite bottom-right entry, where S is self's Gram matrix.
        """
        try:
            return self.__change_of_basis_matrix
        except AttributeError:
            S = self._lorentz_gram_matrix()
            b = S.rows()[0]
            b_perp = matrix(b).transpose().kernel().basis()
            e0 = vector([0] * S.nrows())
            e0[0] = 1
            self.__change_of_basis_matrix = matrix([e0] + b_perp)
            return self.__change_of_basis_matrix

    def is_lorentzian(self):
        return True

    def is_lorentzian_plus_II(self):
        return False

    def is_positive_definite(self):
        return False

    def _lifts_have_fourier_jacobi_expansion(self):
        s = self.lift_qexp_representation
        if s == 'PD+II':
            return True
        elif s is None:
            return False
        elif len(s) == 3:
            if s[0] == 'hermite':
                return True
        return False

    def orthogonalized_gram_matrix(self):
        r"""
        Compute a Gram matrix of a finite-index sublattice that splits orthogonally into a positive-definite lattice and a negative-definite line.

        This returns a * S * a.transpose(), where ``S`` is self's Gram matrix and ``a`` is the result of self.change_of_basis_matrix()
        """
        try:
            return self.__orthogonalized_gram_matrix
        except AttributeError:
            S = self._lorentz_gram_matrix()
            a = self.change_of_basis_matrix()
            self.__orthogonalized_gram_matrix = a * S * a.transpose()
            return self.__orthogonalized_gram_matrix

    def _N(self):
        return Integer(1)

    def _lorentz_gram_matrix(self):
        return self.gram_matrix()


class RescaledHyperbolicPlane(WeilRepLorentzian):
    r"""
    Represents the rescaled hyperbolic plane (i.e. Z^2, with quadratic form (x, y) -> Nxy for some N).

    The main use of this is to provide certain orthogonal modular forms with Fourier--Jacobi expansions. You can add a RescaledHyperbolicPlane to a positive-definite WeilRep to produce input forms whose lifts are given as Fourier--Jacobi series instead of the default 't', 'x', 'r_0,...' For example:

    w = WeilRep(matrix([[2]]))
    w = w + II(3)
    """

    def __init__(self, N, **kwargs):
        if 'K' in kwargs.keys() or N not in ZZ:
            from .unitary import HermitianRescaledHyperbolicPlane
            self.__class__ = HermitianRescaledHyperbolicPlane
            HermitianRescaledHyperbolicPlane.__init__(self, N, **kwargs)
            return None
        self.__N = N
        S = matrix([[0, N], [N, 0]])
        self._WeilRep__gram_matrix = S
        self._WeilRep__quadratic_form = QuadraticForm(S)
        self._WeilRep__eisenstein = {}
        self._WeilRep__cusp_forms_basis = {}
        self._WeilRep__modular_forms_basis = {}
        self._WeilRep__vals = {}
        self._WeilRep__valsm = {}
        self.lift_qexp_representation = 'PD+II'

    def _N(self):
        return self.__N

    def _is_positive_definite_plus_II(self):
        return True

    def _pos_def_gram_matrix(self):
        return matrix([])


def II(N, **kwargs):  # short constructor for rescaled hyperbolic planes
    return RescaledHyperbolicPlane(N, **kwargs)


class WeilRepModularFormLorentzian(WeilRepModularForm):
    r"""

    This is a class for modular forms attached to Lorentzian lattices or Lorentzian lattices + II(N) for some N. It provides the additive theta lift and the Borcherds lift.

    """

    def __init__(self, k, f, w):
        self._WeilRepModularForm__weight = k
        self._WeilRepModularForm__fourier_expansions = f
        self._WeilRepModularForm__weilrep = w
        self._WeilRepModularForm__gram_matrix = w.gram_matrix()

    def _weight_one_theta_lift_constant_term(self):
        r"""
        Compute the constant term in the additive theta lift to weight 1.

        This should not be called directly.

        The additive theta lift does not map cusp forms to cusp forms when the target has weight 1. (for subgroups of SL_2 this means weight 2). We try to compute the missing constant term here.

        NOTE: theta lifts of weight 1 only exist for lattices of signature (2, n) with n <= 4.

        OUTPUT: a rational number
        """
        if not self:
            return 0
        w = self.weilrep()
        nrows = w.gram_matrix().nrows()
        extra_plane = w.is_lorentzian_plus_II()
        N = w._N()
        if w.lift_qexp_representation == 'PD+II':
            a = identity_matrix(nrows - 2*extra_plane)
            a[-1, 0] = -1
            if extra_plane:
                w = WeilRepLorentzian(a.transpose() * w.gram_matrix()[1:-1, 1:-1] * a) + II(N)
            else:
                w = WeilRepLorentzian(a.transpose() * w.gram_matrix() * a)
            if extra_plane:
                z = matrix([[1]])
                a = block_diagonal_matrix([z, a, z])
            x = self.conjugate(a, w=w)
        else:
            x = self
        if nrows > 1:
            if extra_plane:
                a = matrix(nrows)
                a[0, 0], a[-1, 1] = 1, 1
                for i in range(nrows - 2):
                    a[i + 1, (i + 2) % nrows] = 1
                x = x.conjugate(a)
                nrows -= 2
            while nrows != 1:
                x = x.theta_contraction()
                nrows -= 1
        S = x.gram_matrix()
        s = S[-1, -1]
        if extra_plane:
            A = matrix([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
            x = x.conjugate(A, w=WeilRep(matrix([[s]])) + II(N))
        x = x.theta_lift(constant_term_weight_one=False)
        f = x.fourier_expansion()
        level = -s * N // 2
        if euler_phi(N) <= 2:
            G = Gamma0_constructor(level)
        else:
            G = Gamma1_constructor(level)
        prec = f.prec()
        K = f.base_ring()
        m = ModularForms(G, 2, prec=prec).basis()
        A = matrix(K, [[z.qexp(prec)[n] for n in range(1, prec)] for z in m])
        v = vector(K, [f[n] for n in range(1, prec)])
        sol = A.solve_left(v)  # ValueError if f is not modular up to a constant
        c0 = vector(K, [z.qexp(1)[0] for z in m])
        if any(u * c0 for u in A.left_kernel().basis()):
            raise IndexError('precision too low to determine the constant term')
        return sol * c0 - f[0]

    def theta_lift(self, prec=None, constant_term_weight_one=True):
        r"""
        Compute the (additive) theta lift.

        This computes the additive theta lift (e.g. Shimura lift; Doi--Naganuma lift; etc) of the given vector-valued modular form.

        INPUT:
        - ``prec`` -- max precision (default None). (This is limited by the precision of the input. If prec is None then we compute as much as possible.)
        - ``constant_term_weight_one`` -- boolean (default True) for internal use. If False then we don't bother correcting the constant term when the result has weight 1.

        OUTPUT: OrthogonalModularFormLorentzian

        EXAMPLES::

            sage: from weilrep import *
            sage: WeilRep(matrix([[-2, 0, 0], [0, 2, 1], [0, 1, 2]])).cusp_forms_basis(11/2, 5)[0].theta_lift()
            t + ((-6*r_0^-1 - 6)*x^-1 + (-6*r_0^-1 + 12 - 6*r_0) + (-6 - 6*r_0)*x)*t^2 + ((15*r_0^-2 + 24*r_0^-1 + 15)*x^-2 + (24*r_0^-2 - 24*r_0^-1 - 24 + 24*r_0)*x^-1 + (15*r_0^-2 - 24*r_0^-1 + 162 - 24*r_0 + 15*r_0^2) + (24*r_0^-1 - 24 - 24*r_0 + 24*r_0^2)*x + (15 + 24*r_0 + 15*r_0^2)*x^2)*t^3 + O(t^4)

            sage: from weilrep import *
            sage: w = WeilRep(matrix([[2]]))
            sage: (w + II(1) + II(4)).modular_forms_basis(1/2, 15)[0].theta_lift()
            -1/4 - q - s - q^2 + (-r^-2 - 2 - r^2)*q*s - s^2 + (-2*r^-2 - 2*r^2)*q^2*s + (-2*r^-2 - 2*r^2)*q*s^2 - q^4 + (-r^-4 - 2 - r^4)*q^2*s^2 - s^4 + (-2)*q^5 + (-r^-4 - 2 - r^4)*q^4*s + (-r^-4 - 2 - r^4)*q*s^4 + (-2)*s^5 + (-2*r^-4 - 2*r^-2 - 2*r^2 - 2*r^4)*q^5*s + (-2*r^-4 - 2*r^4)*q^4*s^2 + (-2*r^-4 - 2*r^4)*q^2*s^4 + (-2*r^-4 - 2*r^-2 - 2*r^2 - 2*r^4)*q*s^5 + (-2*r^-6 - 2*r^-2 - 2*r^2 - 2*r^6)*q^5*s^2 + (-2*r^-6 - 2*r^-2 - 2*r^2 - 2*r^6)*q^2*s^5 + O(q, s)^8
        """
        w = self.weilrep()
        extra_plane = w.is_lorentzian_plus_II()
        s = w.lift_qexp_representation
        if w._lifts_have_fourier_jacobi_expansion():
            S = w.gram_matrix()
            A = identity_matrix(S.nrows())
            if extra_plane:
                A[-2, 1] = -1
                N = w._N()
                S = A.transpose() * S * A
                w = WeilRepLorentzianPlusII(S, S[1:-1, 1:-1], N)
            else:
                A[-1, 0] = -1
                w = WeilRepLorentzian(A.transpose() * S * A)
            w.lift_qexp_representation = s
            X = self.conjugate(A, w=w)
        else:
            X = self
        prec0 = self.precision()
        val = self.valuation()
        if val < 0:
            raise ValueError('Nonholomorphic input function in theta lift.')
        if prec is None:
            prec = isqrt(4 * prec0)
        else:
            prec = min(prec, isqrt(4 * prec0))
        wt = self.weight()
        coeffs = X.coefficients()
        S = w._lorentz_gram_matrix()
        s_0 = w.orthogonalized_gram_matrix()
        if self.is_symmetric() == 1:
            eps = 1
        else:
            eps = -1
        nrows = Integer(s_0.nrows())
        k = wt + nrows/2 - 1
        C = 0
        if k == 1 and constant_term_weight_one:
            if val < 0:
                return NotImplemented
            try:
                C = X._weight_one_theta_lift_constant_term()
            except (IndexError, ValueError):
                print('Warning: I could not find the correct constant term! Please use a higher precision.')  # WARNING: we will keep computing!! even though the output is almost certainly wrong!
        elif k <= 0:
            return NotImplemented
        N = Integer(w._N())
        if N <= 2:
            K = QQ
            if N == 1:
                zeta = 1
            else:
                zeta = -1
        else:
            K = CyclotomicField(N, 'mu%d' % N)
            zeta, = K.gens()
        if nrows > 1:
            if nrows > 2:
                rb = LaurentPolynomialRing(K, [f'r_{i}' for i in range(nrows - 2)])
            else:
                rb = K
            rb_x, x = LaurentPolynomialRing(rb, 'x').objgen()
        else:
            rb_x = K
            x = 1
        extra_plane = False
        t, = PowerSeriesRing(rb_x, 't').gens()
        a = w.change_of_basis_matrix()
        a_tr = a.transpose()
        scale = Integer(a.determinant())
        b_norm = s_0[0, 0]
        s_0 = s_0[1:, 1:]
        s_0inv = s_0.inverse()
        new_prec = ceil(prec * prec * scale * scale / (-4 * b_norm) + prec)
        if nrows >= 3:
            v_matrix = _, _, vs_matrix = pari(s_0inv).qfminim(4 * new_prec, flag=2)
            vs_list = vs_matrix.sage().columns()
            rb0 = rb.gens()[0]
        elif nrows == 2:
            vs_list = [vector([n]) for n in range(1, isqrt(4 * new_prec * s_0[0, 0]))]
        else:
            vs_list = []
        lift = O(t ** prec)
        negative = lambda v: next(s for s in v if s) < 0
        if not w.is_lorentzian():
            extra_plane = True
            if k > 1:
                y, = PolynomialRing(QQ, 'y').gens()
                bp = bernoulli_polynomial(y, Integer(k))
                for i in srange(N):
                    zeta_i = zeta ** i
                    try:
                        c = coeffs[tuple([i / N] + [0]*(nrows + 2))]
                        if c:
                            lift -= c * sum([bp(j / N) * (zeta_i ** j) for j in srange(1, N + 1)])
                    except KeyError:
                        pass
                lift *= (N ** (k - 1)) / (k + k)
        elif k % 2 == 0:
            try:
                c = coeffs[tuple([0]*(nrows + 1))]
                if c:
                    lift -= c * bernoulli(k) / (k + k)
            except KeyError:
                pass
        for v in vs_list:
            sv = s_0inv * v
            j = 1
            while j < prec:
                prec_j = prec//j + 1
                v_big = vector([-j / b_norm] + list(sv))
                z = a_tr * v_big
                v_big_2 = vector([-j / b_norm] + list(-sv))
                sz = S * z
                z_2 = a_tr * v_big_2
                sz_2 = S * z_2
                m = x ** v[0]
                if nrows >= 3:
                    if nrows >= 4:
                        m *= rb.monomial(*v[1:])
                    else:
                        m *= rb0 ** v[1]
                if negative(sz):
                    norm_z = z * sz / 2
                    if extra_plane:
                        z = vector([0] + list(z) + [0])
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        lift += c * sum([n ** (k - 1) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                    except KeyError:
                        if -norm_z >= prec0:
                            prec = j
                            break
                        pass
                    if extra_plane:
                        for i in srange(1, N):
                            z[0] = i / N
                            zeta_i = zeta ** i
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                lift += c * sum([n ** (k - 1) * (zeta_i ** n) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                            except KeyError:
                                pass
                if negative(sz_2):
                    z = z_2
                    sz = sz_2
                    norm_z = z * sz / 2
                    m = ~m
                    if extra_plane:
                        z = vector([0] + list(z) + [0])
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        lift += c * sum([n ** (k - 1) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                    except KeyError:
                        if -norm_z >= prec0:
                            prec = j
                            break
                        pass
                    if extra_plane:
                        for i in srange(1, N):
                            z[0] = i / N
                            zeta_i = zeta ** i
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                lift += c * sum([n ** (k - 1) * (zeta_i ** n) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                            except KeyError:
                                pass
                j += 1
        v_big = vector([QQ(0)] * nrows)
        for j in srange(1, prec):
            v_big[0] = -j / b_norm
            z = a_tr * v_big
            sz = S * z
            norm_z = z * sz / 2
            if extra_plane:
                z = vector([0] + list(z) + [0])
                for i in srange(N):
                    z[0] = i / N
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        lift += c * sum([n ** (k - 1) * (zeta ** (i * n)) * t ** (n * j) for n in srange(1, prec//j + 1)])
                    except KeyError:
                        pass
            else:
                try:
                    c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                    lift += c * sum([n ** (k - 1) * t ** (n * j) for n in srange(1, prec//j + 1)])
                except KeyError:
                    if -norm_z >= self.precision():
                        prec = j
                        break
                    pass
        if eps == -1 and extra_plane and N >= 3:
            lift /= sum(zeta**i - zeta**(-i) for i in range(1, (N + 1)//2))
        return OrthogonalModularForm(k, w, lift + C + O(t ** prec), scale=1, weylvec=vector([0]*nrows), qexp_representation=w.lift_qexp_representation)

    def weyl_vector(self, z = None):
        r"""
        Compute the Weyl vector for the Borcherds lift.


        ALGORITHM: If the lattice splits a rescaled hyperbolic plane i.e. L = U(N) + K, then at the cusp corresponding to U(N) we use Borcherds' formula (theorem 10.4 of Automorphic forms with singularities on Grassmannians).
        At cusps other than U(N) we use the wall crossing formula.
        If the lattice does not split then we multiply by the input form by a modular form whose theta contraction is 1 and compute the Weyl vector by the pullback trick.

        INPUT:
        - ``z`` -- (optional) a primitive norm-zero vector to fix as the cusp.

        EXAMPLES::

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(matrix([[-2]]))
            sage: X = m.borcherds_input_Qbasis(1, 5)
            sage: [x.weyl_vector() for x in X]
            [(1/12), (-1/2), (-1/3)]

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(diagonal_matrix([-2, 2, 2]))
            sage: m.borcherds_input_Qbasis(1/2, 5)[3].weyl_vector()
            (1, 0, 1)
        """
        from .weilrep import WeilRep
        w = self.weilrep()
        S0 = w._lorentz_gram_matrix()
        n0 = S0.nrows()
        if not self:
            return vector([0] * n0)
        lex_sign = lambda Sv, seq: next((1 if Sv * s > 0 else -1 for s in seq if Sv * s), 0)
        prec = max(0, ceil(-self.valuation())) + 2
        while 1:
            # adjoin lattices A_1(M) until the lattice is isotropic and of rank at least 3
            X = self.reduce_precision(min(prec, self.precision()))
            S = X.gram_matrix()
            n = n0
            I = identity_matrix(ZZ, n)
            target = [-I.column(0)] + [-I.column(i) for i in range(n - 1, 0, -1)]
            while n < 3 or pari(S).qfsolve().type() == 't_INT':  # qfsolve returns -1 or a prime p when S is anisotropic
                if n == 1:
                    M = Integer(-S[0, 0] / 2).squarefree_part()
                else:
                    M = next((M for M in srange(1, 50) if pari(block_diagonal_matrix([S, matrix([[2 * M]])])).qfsolve().type() != 't_INT'), 1)
                p = max(X.precision(), 1) + 1
                psi = WeilRep(matrix([[2]])).nearly_holomorphic_modular_forms_basis(-Integer(1)/2, Integer(1)/4, M * p + M + 1)[0]
                if M > 1:
                    psi = psi.hecke_V(M)
                X = X * (psi * M / (12 * sum(divisors(M))) )
                S = X.gram_matrix()
                n += 1
                target = [vector(list(s) + [0]) for s in target] + [-vector([0] * (n - 1) + [1])]
            S_inv = S.inverse()
            P = vector(QQ, target[0])
            SP = S * P
            # choose isotropic vectors e, f with e*P > 0 and f*P < 0
            split = lambda e, f: matrix(ZZ, [e] + matrix(ZZ, [S * e, S * f]).transpose().kernel().basis_matrix().LLL().rows() + [f]).transpose()
            B = None
            if z is None:
                G = S - 2 * matrix(QQ, SP).transpose() * matrix(QQ, SP) / (P * SP)  # majorant at P
                d = denominator(G)
                bound = 2 * d
                for _ in range(6):
                    _, _, vs = pari(matrix(ZZ, d * G)).qfminim(bound)
                    iso = [vector(ZZ, v) for v in vs.sage().columns()]
                    iso = [v if v * SP < 0 else -v for v in iso if not v * S * v]
                    pairs = [(abs(split(-u, v).determinant()), -(u * SP) * (v * SP) / (u * S * v), i, j) for i, v in enumerate(iso) for j, u in enumerate(iso[:i]) if u * S * v]
                    if pairs:
                        _, _, i, j = min(pairs)
                        B = split(-iso[j], iso[i])
                        break
                    bound *= 4
                else:
                    z = pari(S).qfsolve().sage()
                    z = z.columns()[0] if hasattr(z, 'columns') else z
            if B is None:
                z = vector(QQ, list(z) + [0] * (n - len(z)))
                z = vector(ZZ, z * denominator(z) / GCD(list(z * denominator(z))))
                if z * SP < 0:
                    z = -z
                D, U, V = matrix(ZZ, [S * z]).smith_form()
                y = U[0, 0] * V.column(0)  # (y, z) = gcd of the entries of S * z
                z2 = D[0, 0] * y - (y * S * y / 2) * z
                z2 = vector(ZZ, z2 / GCD(list(z2)))
                B = split(z, -z2 if z2 * SP > 0 else z2)
            SB = B.transpose() * S * B
            N = SB[0, -1]
            K = SB[1:-1, 1:-1]
            r = K.nrows()
            K_inv = K.inverse()
            to_L = (B.transpose() * S).inverse()
            XB = X.conjugate(B, w = WeilRep(SB))
            XK = XB.reduce_lattice(z=vector([1] + [0] * (n - 1)), z_prime=vector([0] * (n - 1) + [Integer(1) / N]))
            if XB.precision() >= 1 and XK.precision() >= 1:
                break
            if prec >= self.precision():
                raise ValueError('Insufficient precision for the Weyl vector')
            prec *= 2
        coeffs = X.principal_part_coefficients()
        norms = set(-g[-1] for g, c in coeffs.items() if c and g[-1] < 0)
        m_max = max(norms, default=1)
        XBcoeff = XB.principal_part_coefficients()
        XKcoeff = XK.coefficients()
        val_K = min(XB.valuation(), XK.valuation())
        e2 = eisenstein_series_qexp(2, 2 - floor(val_K))
        d = lcm([x.denominator() for x in K_inv.list()])
        _, _, vs = pari(matrix(ZZ, d * K_inv)).qfminim(floor(d * (2 - 2 * val_K)))
        K_vectors = {QQ(0): [vector(ZZ, [0] * r)]}  # vectors S_K * lambda, lambda in K', sorted by q(lambda)
        rho_e = sum(XKcoeff.get(tuple([0] * r + [m]), 0) * e2[-m] for m in srange(floor(val_K), 1))  # constant term of <X_K, Theta_K> * E_2
        rho_K = vector(QQ, [0] * r)
        rho_f = sum(XBcoeff.get(tuple([i / N] + [0] * n), 0) * bernoulli_polynomial(i / N, 2) / 4 for i in srange(N))
        for v0 in vs.sage().columns():
            for v in (vector(ZZ, v0), -vector(ZZ, v0)):
                y = [frac(x) for x in K_inv * v]
                h = v * K_inv * v / 2
                K_vectors.setdefault(h, []).append(v)
                rho_e += sum(XKcoeff.get(tuple(y + [-h - j]), 0) * e2[j] for j in srange(floor(-h - val_K) + 1))
                if next(s for s in reversed(v) if s) > 0:
                    for i in srange(N):
                        c = XBcoeff.get(tuple([i / N] + y + [0, -h]), 0)
                        rho_K += c * (1 - 2 * frac(-i / N)) * v / 2
                        rho_f += c * bernoulli_polynomial(i / N, 2) / 2
        rho = to_L * vector([rho_e] + list(rho_K) + [N * rho_f])
        # go along the path f-e*t (t=0 to c := e*P / |f*P|), keep track of wall crossing r^{\perp}
        e, f = B.column(0), B.column(n - 1)
        eps = 1 / (N * m_max + 1)
        seq = [-e + eps * f] + [-k for k in reversed(B.columns()[1:-1])]
        C = (e * SP) / abs(f * SP)
        mid = [-e + C * f] + target[1:]
        walls = []
        for m in norms:
            walls.extend(vector([0] + list(v) + [0]) for v in K_vectors.get(m, []))
            for p_e in srange(1, isqrt(floor(C * N * m)) + 1):
                for p_f in srange(ceil(p_e / C), floor(N * m / p_e) + 1):
                    for v in K_vectors.get(m - p_e * p_f / N, []):
                        walls.extend([vector([p_e] + list(v) + [p_f]), vector([-p_e] + list(-v) + [-p_f])])
        # (4b) wall crossing from -e + C*f to P.
        P1 = vector(QQ, mid[0])
        n1, n2, n12 = P1 * S * P1, P * SP, P1 * SP
        G = S_inv - 2 * matrix(QQ, P1).transpose() * matrix(QQ, P1) / n1
        d = lcm([x.denominator() for x in G.list()])
        if norms:
            _, _, vs = pari(matrix(ZZ, d * G)).qfminim(floor(d * 8 * m_max * n12 * n12 / (n1 * n2)))
            vs = [vector(ZZ, v) for v in vs.sage().columns()]
        else:
            vs = []
        crossings = [(seq, mid, S * to_L * p) for p in walls] + [(mid, target, v if lex_sign(v, mid) > 0 else -v) for v in vs]
        for seq1, seq2, v in crossings:
            if all(x in ZZ for x in v) and lex_sign(v, seq1) > 0 and lex_sign(v, seq2) < 0:
                lamb = S_inv * v
                rho += coeffs.get(tuple([frac(x) for x in lamb] + [-(v * lamb) / 2]), 0) * lamb
        T = w.change_of_basis_matrix() * S0
        T.rescale_row(0, -1)
        return T * rho[:n0]


    def borcherds_lift(self, prec=None, omit_weyl_vector=False, weyl_vector=None, verbose=False):
        r"""
        Compute the Borcherds lift.

        INPUT:
        - ``prec`` -- precision (optional). The precision of the output is limited by the precision of the input. However if ``prec`` is given then the output precision will not exceed ``prec``.

        OUTPUT: OrthogonalModularForm of weight equal to (1/2) of self's constant term.

        EXAMPLES::

            sage: from weilrep import *
            sage: WeilRep(matrix([[-10]])).theta_series(50).borcherds_lift()
            q^(1/4) - q^(5/4) - q^(9/4) + q^(25/4) + 2*q^(29/4) - 2*q^(41/4) + q^(45/4) - q^(49/4) + O(q^(61/4))

            sage: from weilrep import *
            sage: x = polygen(QQ, 'x')
            sage: K.<sqrt5> = NumberField(x * x - 5)
            sage: HMF(K).borcherds_input_Qbasis(1, 5)[0].borcherds_lift()
            -q1^(-1/10*sqrt5 + 1/2)*q2^(1/10*sqrt5 + 1/2) + q1^(1/10*sqrt5 + 1/2)*q2^(-1/10*sqrt5 + 1/2) + q1^(-2/5*sqrt5 + 1)*q2^(2/5*sqrt5 + 1) + 10*q1^(-1/5*sqrt5 + 1)*q2^(1/5*sqrt5 + 1) - 10*q1^(1/5*sqrt5 + 1)*q2^(-1/5*sqrt5 + 1) - q1^(2/5*sqrt5 + 1)*q2^(-2/5*sqrt5 + 1) - 120*q1^(-3/10*sqrt5 + 3/2)*q2^(3/10*sqrt5 + 3/2) + 108*q1^(-1/10*sqrt5 + 3/2)*q2^(1/10*sqrt5 + 3/2) - 108*q1^(1/10*sqrt5 + 3/2)*q2^(-1/10*sqrt5 + 3/2) + 120*q1^(3/10*sqrt5 + 3/2)*q2^(-3/10*sqrt5 + 3/2) - 10*q1^(-4/5*sqrt5 + 2)*q2^(4/5*sqrt5 + 2) + 108*q1^(-3/5*sqrt5 + 2)*q2^(3/5*sqrt5 + 2) + 156*q1^(-2/5*sqrt5 + 2)*q2^(2/5*sqrt5 + 2) + 140*q1^(-1/5*sqrt5 + 2)*q2^(1/5*sqrt5 + 2) - 140*q1^(1/5*sqrt5 + 2)*q2^(-1/5*sqrt5 + 2) - 156*q1^(2/5*sqrt5 + 2)*q2^(-2/5*sqrt5 + 2) - 108*q1^(3/5*sqrt5 + 2)*q2^(-3/5*sqrt5 + 2) + 10*q1^(4/5*sqrt5 + 2)*q2^(-4/5*sqrt5 + 2) - q1^(-11/10*sqrt5 + 5/2)*q2^(11/10*sqrt5 + 5/2) - 108*q1^(-9/10*sqrt5 + 5/2)*q2^(9/10*sqrt5 + 5/2) + 140*q1^(-7/10*sqrt5 + 5/2)*q2^(7/10*sqrt5 + 5/2) - 625*q1^(-1/2*sqrt5 + 5/2)*q2^(1/2*sqrt5 + 5/2) - 810*q1^(-3/10*sqrt5 + 5/2)*q2^(3/10*sqrt5 + 5/2) + 728*q1^(-1/10*sqrt5 + 5/2)*q2^(1/10*sqrt5 + 5/2) - 728*q1^(1/10*sqrt5 + 5/2)*q2^(-1/10*sqrt5 + 5/2) + 810*q1^(3/10*sqrt5 + 5/2)*q2^(-3/10*sqrt5 + 5/2) + 625*q1^(1/2*sqrt5 + 5/2)*q2^(-1/2*sqrt5 + 5/2) - 140*q1^(7/10*sqrt5 + 5/2)*q2^(-7/10*sqrt5 + 5/2) + 108*q1^(9/10*sqrt5 + 5/2)*q2^(-9/10*sqrt5 + 5/2) + q1^(11/10*sqrt5 + 5/2)*q2^(-11/10*sqrt5 + 5/2) + O(q1, q2)^6

            sage: from weilrep import *
            sage: m = OrthogonalModularForms(II(1))
            sage: X = m.borcherds_input_Qbasis(1, 15)
            sage: X[1].borcherds_lift()
            q^-1 + (-s^-1 - 196884*s - 21493760*s^2 - 864299970*s^3 - 20245856256*s^4) + 196884*q + 21493760*q^2 + 864299970*q^3 + 20245856256*q^4 + O(q, s)^5

        """
        w = self.weilrep()
        extra_plane = w.is_lorentzian_plus_II()
        s = w.lift_qexp_representation
        if w._lifts_have_fourier_jacobi_expansion():
            S = w.gram_matrix()
            A = identity_matrix(S.nrows())
            if extra_plane:
                A[-2, 1] = -1
                N = w._N()
                S = A.transpose() * S * A
                w = WeilRepLorentzianPlusII(S, S[1:-1, 1:-1], N)
            else:
                A[-1, 0] = -1
                w = WeilRepLorentzian(A.transpose() * S * A)
            w.lift_qexp_representation = s
            X = self.conjugate(A, w=w)
        else:
            X = self
        prec0 = self.precision()
        val = self.valuation()
        prec0val = prec0 - val
        if prec is None:
            prec = isqrt(4 * (prec0+val))
        else:
            prec = min(prec, isqrt(4 * (prec0+val)))
        prec += 1
        wt = self.weight()
        coeffs = dict(X.coefficients())
        S = w._lorentz_gram_matrix()
        s_0 = w.orthogonalized_gram_matrix()
        nrows = Integer(S.nrows())
        N = Integer(w._N())
        if N <= 2:
            K = QQ
            if N == 1:
                zeta = Integer(1)
            else:
                zeta = -Integer(1)
        else:
            K = CyclotomicField(N, 'mu%d' % N)
            zeta, = K.gens()
        try:
            k = Integer(coeffs[tuple([0] * (nrows + 1))]) / 2
        except KeyError:
            try:
                k = Integer(coeffs[tuple([0] * (nrows + 3))]) / 2
            except KeyError:
                k = Integer(0)
        if nrows > 1:
            if nrows > 2:
                rb = LaurentPolynomialRing(K, [f'r_{i}' for i in range(nrows - 2)])
            else:
                rb = K
            rb_x, x = LaurentPolynomialRing(rb, 'x').objgen()
        else:
            rb_x = K
            x = 1
        r, t = PowerSeriesRing(rb_x, 't').objgen()
        if omit_weyl_vector:
            weyl_vector = vector([0] * nrows)
        elif weyl_vector is not None:
            pass
        elif extra_plane:
            weyl_vector = X.reduce_lattice(z=vector([1] + [0] * (nrows + 1))).weyl_vector()
        else:
            weyl_vector = X.weyl_vector()
        a = w.change_of_basis_matrix()
        a_tr = a.transpose()
        d = denominator(weyl_vector)
        weyl_vector *= d
        scale = Integer(a.determinant())
        b_norm = s_0[0, 0]
        s_0 = s_0[1:, 1:]
        s_0inv = s_0.inverse()
        new_prec = ceil(prec * (prec * scale * scale / (-4 * b_norm) + 2))
        if nrows >= 3:
            v_matrix = _, _, vs_matrix = pari(s_0inv).qfminim(4 * new_prec, flag=2)
            vs_list = vs_matrix.sage().columns()
            rb0 = rb.gens()[0]
        elif nrows == 2:
            vs_list = [vector([n]) for n in range(1, isqrt(4 * new_prec * s_0[0, 0]))]
        else:
            vs_list = []
        h = O(t ** prec)
        log_f = h
        const_f = rb_x(1)
        den_f = rb_x(1)
        val = self.valuation(exact=True)
        excluded_vectors = set()
        rpoly, tpoly = PolynomialRing(K, 'tpoly').objgen()
        rpoly_ff = FractionField(rpoly)
        negative = lambda v: v[0] < 0 or next(s for s in reversed(v[1:]) if s) < 0
        if nrows >= 2:
            weyl_diff = weyl_vector[0] - weyl_vector[1]
        else:
            weyl_diff = 0
        row0 = S.rows()[0]
        for v in vs_list:
            sv = s_0inv * v
            vnorm = v * sv / 2
            j_bound = 1
            if j_bound < prec:
                v *= d
                m = x**v[0]
                if nrows >= 3:
                    if nrows >= 4:
                        m *= rb.monomial(*v[1:])
                    else:
                        m *= rb0**v[1]
                for j in srange(j_bound, prec):
                    v_big = vector([-j / b_norm] + list(sv))
                    z = a_tr * v_big
                    sz = S * z
                    norm_z = j * j / (b_norm + b_norm) + vnorm
                    if extra_plane:
                        z = vector([0] + list(z) + [0])
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        log_f += c * log(1 - t**j * m + h)
                        if verbose:
                            print('Multiplying by factor: (%s)^%s' % (1 - t**j * m, c))
                    except KeyError:
                        if -norm_z >= prec0:
                            prec = j
                            h = O(t ** j)
                            break
                        pass
                    if extra_plane:
                        for i in srange(1, N):
                            z[0] = i / N
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                log_f += c * log(1 - (zeta**i) * (t ** j) * m + h)
                                if verbose:
                                    print('Multiplying by factor: (%s)^%s' % (1 - zeta**i * t**j * m, c))
                            except KeyError:
                                pass
                    v_big = vector([-j / b_norm] + list(-sv))
                    z = a_tr * v_big
                    if extra_plane:
                        z = vector([0] + list(z) + [0])
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        log_f += c * log(1 - t**j * ~m + h)
                        if verbose:
                            print('Multiplying by factor: (%s)^%s' % (1 - t**j * ~m, c))
                    except KeyError:
                        if -norm_z >= prec0:
                            prec = j
                            h = O(t ** j)
                            break
                        pass
                    if extra_plane:
                        for i in srange(1, N):
                            z[0] = i / N
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                log_f += c * log(1 - (zeta ** i) * (t ** j) * ~m + h)
                                if verbose:
                                    print('Multiplying by factor: (%s)^%s' % (1 - zeta**i * t**j * ~m, c))
                            except KeyError:
                                pass
            if nrows > 1:
                p = rpoly(1)
                if (not extra_plane) and tuple(v) not in excluded_vectors and tuple(-v) not in excluded_vectors:
                    v_big = vector([0] + list(sv))
                    z = a_tr * v_big
                    sz = S * z
                    if not negative(sz):
                        v *= -1
                        m = ~m
                        sv *= -1
                        z *= -1
                        sz *= -1
                    norm_z = z * sz / 2
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        if c > 0:
                            const_f *= (1 - m + h) ** c
                        else:
                            p *= (1 - tpoly) ** c
                            for j in range(2, isqrt(-val / norm_z) + 1):
                                try:
                                    c_new = coeffs[tuple([frac(j * y) for y in z] + [-j * j * norm_z])]
                                    p *= (1 - tpoly**j) ** c_new
                                    excluded_vectors.add(tuple(j * v))
                                except KeyError:
                                    pass
                    except KeyError:
                        pass
                elif extra_plane:
                    v_big = vector([0] + list(sv))
                    z = a_tr * v_big
                    sz = S * z
                    if not negative(sz):
                        v *= -1
                        m = ~m
                        sv *= -1
                        z *= -1
                        sz *= -1
                    norm_z = z * sz / 2
                    z = vector([0] + list(z) + [0])
                    for i in srange(N):
                        z[0] = i / N
                        mu = zeta ** i
                        vtuple_i = tuple([i] + list(v))
                        if vtuple_i not in excluded_vectors:
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                if c > 0:
                                    const_f *= (1 - mu * m + h) ** c
                                else:
                                    p *= (1 - mu * tpoly) ** c
                                    for j in range(2, isqrt(-val / norm_z) + 1):
                                        v_new = tuple([j*i % N] + list(j * v))
                                        if v_new not in excluded_vectors:
                                            try:
                                                c_new = coeffs[tuple([frac(j * y) for y in z] + [-j * j * norm_z])]
                                                p *= (1 - mu**j * (tpoly**j)) ** c_new
                                                excluded_vectors.add(v_new)
                                            except KeyError:
                                                pass
                            except KeyError:
                                pass
                p = rpoly_ff(p)
                const_f *= rb_x(p.numerator()(m))
                den_f *= rb_x(p.denominator()(m))
                if verbose and p != 1:
                    print('Multiplying by: (%s) / (%s)' % (p.numerator()(m), p.denominator()(m)))
        v = a.rows()[0]
        norm_v = v * S * v / 2
        for j in srange(1, prec):
            jb = -j/b_norm
            norm_z = -norm_v * jb * jb
            if extra_plane:
                for i in srange(N):
                    try:
                        c = coeffs[tuple([i/N] + list(map(frac, jb * v)) + [0, norm_z])]
                        log_f += c * log(1 - zeta**i * t**j + h)
                        if verbose:
                            print('Multiplying by factor: (%s)^%s' % (1 - zeta**i * t**j, c))
                    except KeyError:
                        if not i and norm_z >= prec0:
                            prec = j
                            h = O(t ** j)
                            log_f += h
                            break
                        pass
            else:
                try:
                    c = coeffs[tuple([frac(jb * y) for y in v] + [norm_z])]
                    log_f += c * log(1 - t**j + h)
                    if verbose:
                        print('Multiplying by factor: (%s)^%s' % (1 - t**j, c))
                except KeyError:
                    if norm_z >= prec0:
                        prec = j
                        h = O(t ** j)
                    pass
        weyl_monomial = 1
        if nrows >= 2:
            weyl_monomial = x ** (weyl_vector[1])
            if nrows >= 3:
                if nrows >= 4:
                    weyl_monomial *= rb.monomial(*weyl_vector[2:])
                else:
                    weyl_monomial *= rb0**weyl_vector[-1]
        if extra_plane and N > 1:
            C = Integer(1)
            for i in srange(1, (N + 1) // 2):  # all 0 < i < N/2 (srange(1, N // 2) missed i = (N - 1)/2 for odd N)
                try:
                    c = Integer(coeffs[tuple([i / N] + [0] * (nrows + 2))])
                    C *= (1 - zeta**i)**c
                except KeyError:
                    pass
            try:
                c = Integer(coeffs[tuple([Integer(1) / 2] + [0] * (nrows + 2))])
                C *= Integer(2)**Integer(c / 2)
            except (KeyError, TypeError):
                pass
            const_f *= C
        f = exp(log_f) * const_f
        f = f.V(d) * weyl_monomial * (t ** weyl_vector[0])
        if den_f != 1:
            # fix to handle poles
            if nrows >= 3 and all(e == 0 for e in den_f.exponents()):
                s_f = FractionField(PolynomialRing(K, rb.variable_names()))
                r_f = LaurentPolynomialRing(s_f, 'x')
                conv = lambda y: r_f({e: s_f(c) for e, c in y.dict().items()})
            else:
                r_f = FractionField(rb_x)
                conv = r_f
            den_f = conv(den_f)
            if f in PowerSeriesRing(rb_x, 't'):
                f = PowerSeriesRing(r_f, 't')([conv(y) / den_f for y in f.padded_list(f.prec())]).add_bigoh(f.prec())
            else:
                f = LaurentSeriesRing(r_f, 't')([conv(y) / den_f for y in f.list()], f.valuation()).add_bigoh(f.prec())
        return OrthogonalModularForm(k, w, f, scale=d, weylvec=weyl_vector, qexp_representation=w.lift_qexp_representation, ppcoeffs=self.principal_part_coefficients())


class WeilRepLorentzianPlusII(WeilRepLorentzian):

    def __init__(self, S, lorentz_S, N, lift_qexp_representation=None):
        # S should be a Lorentzian lattice in which the bottom-right entry is negative!!
        self._WeilRep__gram_matrix = S
        self._WeilRep__quadratic_form = QuadraticForm(S)
        self._WeilRep__eisenstein = {}
        self._WeilRep__cusp_forms_basis = {}
        self._WeilRep__modular_forms_basis = {}
        self.lift_qexp_representation = lift_qexp_representation
        self.__lorentz_gram_matrix = lorentz_S
        self.__N = N

    def _N(self):
        return self.__N

    def _lorentz_gram_matrix(self):
        return self.__lorentz_gram_matrix

    def is_lorentzian(self):
        return False

    def is_lorentzian_plus_II(self):
        return True


def _theta_lifts(X, prec=None, constant_term_weight_one=True):
    Xref = X[0]
    w = Xref.weilrep()
    extra_plane = w.is_lorentzian_plus_II()
    s = w.lift_qexp_representation
    if w._lifts_have_fourier_jacobi_expansion():
        from .weilrep_modular_forms_class import WeilRepModularFormsBasis
        S = w.gram_matrix()
        A = identity_matrix(S.nrows())
        if extra_plane:
            A[-2, 1] = -1
            N = w._N()
            S = A.transpose() * S * A
            w = WeilRepLorentzianPlusII(S, S[1:-1, 1:-1], N)
        else:
            A[-1, 0] = -1
            w = WeilRepLorentzian(A.transpose() * S * A)
        w.lift_qexp_representation = s
        X = WeilRepModularFormsBasis(X.weight(), [x.conjugate(A, w=w) for x in X], w)
    prec0 = X.precision()
    val = X.valuation()
    if val < 0:
        raise ValueError('Nonholomorphic input function in theta lift.')
    if prec is None:
        prec = isqrt(4 * prec0)
    else:
        prec = min(prec, isqrt(4 * prec0))
    wt = X.weight()
    coeffs = X.coefficients()
    S, s_0 = w._lorentz_gram_matrix(), w.orthogonalized_gram_matrix()
    if self.is_symmetric() == 1:
        eps = 1
    else:
        eps = -1
    nrows = Integer(s_0.nrows())
    k = wt + nrows/2 - 1
    C = 0
    if k == 1 and constant_term_weight_one:
        if val < 0:
            return NotImplemented
        try:
            C = [x._weight_one_theta_lift_constant_term() for x in X]
        except IndexError:
            print('Warning: I could not find the correct constant term! Please use a higher precision.')  # WARNING: we will keep computing!! even though the output is almost certainly wrong!
    elif k <= 0:
        return NotImplemented
    N = w._N()
    if N <= 2:
        K = QQ
        if N == 1:
            zeta = 1
        else:
            zeta = -1
    else:
        K = CyclotomicField(N, 'mu%d' % N)
        zeta, = K.gens()
    if nrows > 1:
        if nrows > 2:
            rb = LaurentPolynomialRing(K, [f'r_{i}' for i in range(nrows - 2)])
        else:
            rb = K
        rb_x, x = LaurentPolynomialRing(rb, 'x').objgen()
    else:
        rb_x = K
        x = 1
    extra_plane = False
    r, t = PowerSeriesRing(rb_x, 't').objgen()
    a = w.change_of_basis_matrix()
    a_tr = a.transpose()
    scale = Integer(a.determinant())
    b_norm = s_0[0, 0]
    s_0 = s_0[1:, 1:]
    s_0inv = s_0.inverse()
    new_prec = ceil(prec * prec * scale * scale / (-4 * b_norm) + prec)
    if nrows >= 3:
        v_matrix = _, _, vs_matrix = pari(s_0inv).qfminim(new_prec, flag=2)
        vs_list = vs_matrix.sage().columns()
        rb0 = rb.gens()[0]
    elif nrows == 2:
        vs_list = [vector([n]) for n in range(1, isqrt(4 * new_prec * s_0[0, 0]))]
    else:
        vs_list = []
    lift = [r.O(prec) for _ in X]
    negative = lambda v: next(s for s in v if s) < 0
    if not w.is_lorentzian():
        extra_plane = True
        if not k % 2:
            y, = PolynomialRing(QQ, 'y').gens()
            bp = bernoulli_polynomial(y, k)
            for i in srange(N):
                zeta_i = zeta ** i
                try:
                    c = coeffs[tuple([i / N] + [0]*(nrows + 2))]
                    if c:
                        lift -= c * sum([bp(j / N) * (zeta_i ** j) for j in srange(1, N + 1)])
                except KeyError:
                    pass
                lift *= (N ** (k - 1)) / (k + k)
        elif k % 2 == 0:
            try:
                c = coeffs[tuple([0]*(nrows + 1))]
                if c:
                    lift -= c * bernoulli(k) / (k + k)
            except KeyError:
                pass
        for v in vs_list:
            pass

    def theta_lift(self, prec=None, constant_term_weight_one=True):
        r"""
        Compute the (additive) theta lift.

        This computes the additive theta lift (e.g. Shimura lift; Doi--Naganuma lift; etc) of the given vector-valued modular form.

        INPUT:
        - ``prec`` -- max precision (default None). (This is limited by the precision of the input. If prec is None then we compute as much as possible.)
        - ``constant_term_weight_one`` -- boolean (default True) for internal use. If False then we don't bother correcting the constant term when the result has weight 1.

        OUTPUT: OrthogonalModularFormLorentzian

        EXAMPLES::

            sage: from weilrep import *
            sage: WeilRep(matrix([[-2, 0, 0], [0, 2, 1], [0, 1, 2]])).cusp_forms_basis(11/2, 5)[0].theta_lift()
            t + ((-6*r_0^-1 - 6)*x^-1 + (-6*r_0^-1 + 12 - 6*r_0) + (-6 - 6*r_0)*x)*t^2 + ((15*r_0^-2 + 24*r_0^-1 + 15)*x^-2 + (24*r_0^-2 - 24*r_0^-1 - 24 + 24*r_0)*x^-1 + (15*r_0^-2 - 24*r_0^-1 + 162 - 24*r_0 + 15*r_0^2) + (24*r_0^-1 - 24 - 24*r_0 + 24*r_0^2)*x + (15 + 24*r_0 + 15*r_0^2)*x^2)*t^3 + O(t^4)

            sage: from weilrep import *
            sage: w = WeilRep(matrix([[2]]))
            sage: (w + II(1) + II(4)).modular_forms_basis(1/2, 15)[0].theta_lift()
            -1/4 - q - s - q^2 + (-r^-2 - 2 - r^2)*q*s - s^2 + (-2*r^-2 - 2*r^2)*q^2*s + (-2*r^-2 - 2*r^2)*q*s^2 - q^4 + (-r^-4 - 2 - r^4)*q^2*s^2 - s^4 + (-2)*q^5 + (-r^-4 - 2 - r^4)*q^4*s + (-r^-4 - 2 - r^4)*q*s^4 + (-2)*s^5 + (-2*r^-4 - 2*r^-2 - 2*r^2 - 2*r^4)*q^5*s + (-2*r^-4 - 2*r^4)*q^4*s^2 + (-2*r^-4 - 2*r^4)*q^2*s^4 + (-2*r^-4 - 2*r^-2 - 2*r^2 - 2*r^4)*q*s^5 + (-2*r^-6 - 2*r^-2 - 2*r^2 - 2*r^6)*q^5*s^2 + (-2*r^-6 - 2*r^-2 - 2*r^2 - 2*r^6)*q^2*s^5 + O(q, s)^8
        """
        w = self.weilrep()
        extra_plane = w.is_lorentzian_plus_II()
        s = w.lift_qexp_representation
        if w._lifts_have_fourier_jacobi_expansion():
            S = w.gram_matrix()
            A = identity_matrix(S.nrows())
            if extra_plane:
                A[-2, 1] = -1
                N = w._N()
                S = A.transpose() * S * A
                w = WeilRepLorentzianPlusII(S, S[1:-1, 1:-1], N)
            else:
                A[-1, 0] = -1
                w = WeilRepLorentzian(A.transpose() * S * A)
            w.lift_qexp_representation = s
            X = self.conjugate(A, w=w)
        else:
            X = self
        prec0 = self.precision()
        val = self.valuation()
        if val < 0:
            raise ValueError('Nonholomorphic input function in theta lift.')
        if prec is None:
            prec = isqrt(4 * prec0)
        else:
            prec = min(prec, isqrt(4 * prec0))
        wt = self.weight()
        coeffs = X.coefficients()
        S = w._lorentz_gram_matrix()
        s_0 = w.orthogonalized_gram_matrix()
        if self.is_symmetric() == 1:
            eps = 1
        else:
            eps = -1
        nrows = Integer(s_0.nrows())
        k = wt + nrows/2 - 1
        C = 0
        if k == 1 and constant_term_weight_one:
            if val < 0:
                return NotImplemented
            try:
                C = self._weight_one_theta_lift_constant_term()
            except IndexError:
                print('Warning: I could not find the correct constant term! Please use a higher precision.')  # WARNING: we will keep computing!! even though the output is almost certainly wrong!
        elif k <= 0:
            return NotImplemented
        N = w._N()
        if N <= 2:
            K = QQ
            if N == 1:
                zeta = 1
            else:
                zeta = -1
        else:
            K = CyclotomicField(N, 'mu%d' % N)
            zeta, = K.gens()
        if nrows > 1:
            if nrows > 2:
                rb = LaurentPolynomialRing(K, [f'r_{i}' for i in range(nrows - 2)])
            else:
                rb = K
            rb_x, x = LaurentPolynomialRing(rb, 'x').objgen()
        else:
            rb_x = K
            x = 1
        extra_plane = False
        t, = PowerSeriesRing(rb_x, 't').gens()
        a = w.change_of_basis_matrix()
        a_tr = a.transpose()
        scale = Integer(a.determinant())
        b_norm = s_0[0, 0]
        s_0 = s_0[1:, 1:]
        s_0inv = s_0.inverse()
        new_prec = ceil(prec * prec * scale * scale / (-4 * b_norm) + prec)
        if nrows >= 3:
            v_matrix = _, _, vs_matrix = pari(s_0inv).qfminim(new_prec, flag=2)
            vs_list = vs_matrix.sage().columns()
            rb0 = rb.gens()[0]
        elif nrows == 2:
            vs_list = [vector([n]) for n in range(1, isqrt(4 * new_prec * s_0[0, 0]))]
        else:
            vs_list = []
        lift = O(t ** prec)
        negative = lambda v: next(s for s in v if s) < 0
        if not w.is_lorentzian():
            extra_plane = True
            if k % 2 == 0:
                y, = PolynomialRing(QQ, 'y').gens()
                bp = bernoulli_polynomial(y, k)
                for i in srange(N):
                    zeta_i = zeta ** i
                    try:
                        c = coeffs[tuple([i / N] + [0]*(nrows + 2))]
                        if c:
                            lift -= c * sum([bp(j / N) * (zeta_i ** j) for j in srange(1, N + 1)])
                    except KeyError:
                        pass
                lift *= (N ** (k - 1)) / (k + k)
        elif k % 2 == 0:
            try:
                c = coeffs[tuple([0]*(nrows + 1))]
                if c:
                    lift -= c * bernoulli(k) / (k + k)
            except KeyError:
                pass
        for v in vs_list:
            sv = s_0inv * v
            j = 1
            while j < prec:
                prec_j = prec//j + 1
                v_big = vector([-j / b_norm] + list(sv))
                z = a_tr * v_big
                v_big_2 = vector([-j / b_norm] + list(-sv))
                sz = S * z
                z_2 = a_tr * v_big_2
                sz_2 = S * z_2
                m = x ** v[0]
                if nrows >= 3:
                    if nrows >= 4:
                        m *= rb.monomial(*v[1:])
                    else:
                        m *= rb0 ** v[1]
                if negative(sz):
                    norm_z = z * sz / 2
                    if extra_plane:
                        z = vector([0] + list(z) + [0])
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        lift += c * sum([n ** (k - 1) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                    except KeyError:
                        if -norm_z >= prec0:
                            prec = j
                            break
                        pass
                    if extra_plane:
                        for i in srange(1, N):
                            z[0] = i / N
                            zeta_i = zeta ** i
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                lift += c * sum([n ** (k - 1) * (zeta_i ** n) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                            except KeyError:
                                pass
                if negative(sz_2):
                    z = z_2
                    sz = sz_2
                    norm_z = z * sz / 2
                    m = ~m
                    if extra_plane:
                        z = vector([0] + list(z) + [0])
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        lift += c * sum([n ** (k - 1) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                    except KeyError:
                        if -norm_z >= prec0:
                            prec = j
                            break
                        pass
                    if extra_plane:
                        for i in srange(1, N):
                            z[0] = i / N
                            zeta_i = zeta ** i
                            try:
                                c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                                lift += c * sum([n ** (k - 1) * (zeta_i ** n) * (m ** n) * t ** (n * j) for n in srange(1, prec_j)])
                            except KeyError:
                                pass
                j += 1
        v_big = vector([QQ(0)] * nrows)
        for j in srange(1, prec):
            v_big[0] = -j / b_norm
            z = a_tr * v_big
            sz = S * z
            norm_z = z * sz / 2
            if extra_plane:
                z = vector([0] + list(z) + [0])
                for i in srange(N):
                    z[0] = i / N
                    try:
                        c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                        lift += c * sum([n ** (k - 1) * (zeta ** (i * n)) * t ** (n * j) for n in srange(1, prec//j + 1)])
                    except KeyError:
                        pass
            else:
                try:
                    c = coeffs[tuple([frac(y) for y in z] + [-norm_z])]
                    lift += c * sum([n ** (k - 1) * t ** (n * j) for n in srange(1, prec//j + 1)])
                except KeyError:
                    if -norm_z >= self.precision():
                        prec = j
                        break
                    pass
        if eps == -1 and extra_plane and N >= 3:
            lift /= sum(zeta**i - zeta**(-i) for i in range(1, (N + 1)//2))
        return OrthogonalModularForm(k, w, lift + C + O(t ** prec), scale=1, weylvec=vector([0]*nrows), qexp_representation=w.lift_qexp_representation)


def _lorentz_laplacian(f):
    r"""
    Apply the Laplace operator.

    WARNING: the Laplace operator does not act on modular forms!
    It is only used to define Rankin--Cohen brackets.
    """
    from weilrep.lifts import OrthogonalModularForm
    w = f.weilrep()
    S = w.orthogonalized_gram_matrix()
    d = f.true_coefficients()
    h = f.true_fourier_expansion()
    rt, t = h.parent().objgen()
    rx, x = h.base_ring().objgen()
    if x != 1:
        r = rx.base_ring()
        rgens = r.gens()
    s = rt(0)
    S_inv = S.inverse()
    scale = f.scale()
    two_scale_sqr = 2 * scale * scale
    for v, c in d.items():
        v = vector(scale * v)
        v0 = v[0]
        monom = t**v0
        if len(v) > 1:
            v1 = v[1]
            monom *= x**v1
            if len(v) > 2:
                monom *= prod(rgens[i]**v for i, v in enumerate(u))
        s += c * (v*S_inv*v/two_scale_sqr) * monom
    return OrthogonalModularForm(f.weight() + 2, w, s.add_bigoh(scale * f.precision()), scale, f.weyl_vector(), qexp_representation=f.qexp_representation())
