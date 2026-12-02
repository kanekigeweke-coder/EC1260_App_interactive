"""Shared pedagogical derivations for confidence-interval tests."""
import streamlit as st

def construction(alt, sym, estimator, error, q, stat, approximate=False, variance=False, numerator='A', sd=False):
    eq=st.latex
    rel=r'\approx' if approximate else '='
    if variance:
        pivot=rf'\frac{{{numerator}}}{{{sym if not sd else sym+"^2"}}}'
        ql,qh=q
        target=sym if not sd else sym+'^2'
        eq(rf'Q={pivot}\sim\chi^2_\nu')
        if alt=='droite':
            eq(rf'P(Q\leq {qh})=1-\alpha')
            eq(rf'P\left({pivot}\leq {qh}\right)=1-\alpha')
            eq(rf'P\left({target}\geq\frac{{{numerator}}}{{{qh}}}\right)=1-\alpha')
        elif alt=='gauche':
            eq(rf'P(Q\geq {ql})=1-\alpha')
            eq(rf'P\left({pivot}\geq {ql}\right)=1-\alpha')
            eq(rf'P\left({target}\leq\frac{{{numerator}}}{{{ql}}}\right)=1-\alpha')
        else:
            eq(rf'P\left({ql}\leq {pivot}\leq {qh}\right)=1-\alpha')
            eq(rf'P\left(\frac{{{numerator}}}{{{qh}}}\leq {target}\leq\frac{{{numerator}}}{{{ql}}}\right)=1-\alpha')
        st.write('Le numérateur et le paramètre sont positifs. Le passage aux inverses renverse les inégalités.')
        if sd: st.write('On prend ensuite la racine carrée des bornes finies, puisque la racine carrée est croissante.')
        return
    pivot=rf'\frac{{{estimator}-{sym}}}{{{error}}}'
    eq(rf'{stat}={pivot}')
    if alt=='droite':
        eq(rf'P({stat}\leq {q}){rel}1-\alpha')
        eq(rf'P\left({pivot}\leq {q}\right){rel}1-\alpha')
        eq(rf'P({estimator}-{sym}\leq {q}({error})){rel}1-\alpha')
        eq(rf'P({sym}\geq {estimator}-{q}({error})){rel}1-\alpha')
    elif alt=='gauche':
        eq(rf'P({stat}\geq -{q}){rel}1-\alpha')
        eq(rf'P\left({pivot}\geq -{q}\right){rel}1-\alpha')
        eq(rf'P({estimator}-{sym}\geq -{q}({error})){rel}1-\alpha')
        eq(rf'P({sym}\leq {estimator}+{q}({error})){rel}1-\alpha')
    else:
        eq(rf'P(-{q}\leq {stat}\leq {q}){rel}1-\alpha')
        eq(rf'P\left(-{q}\leq {pivot}\leq {q}\right){rel}1-\alpha')
        eq(rf'P({estimator}-{q}({error})\leq {sym}\leq {estimator}+{q}({error})){rel}1-\alpha')
    st.write('L’erreur-type est positive. En isolant le paramètre, la multiplication par −1 inverse le sens des inégalités.')
