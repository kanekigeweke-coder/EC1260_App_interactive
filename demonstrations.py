import streamlit as st

def eq(s): st.latex(s)
def demonstrations(category):
    st.title('Démonstrations')
    st.write('On considère un échantillon aléatoire de n observations indépendantes et identiquement distribuées, avec n ≥ 2 et une variance finie strictement positive. Les lois exactes ci-dessous supposent une population normale.')
    eq(r'\bar X=\frac1n\sum_{i=1}^n X_i,\qquad S^2=\frac1{n-1}\sum_{i=1}^n(X_i-\bar X)^2')
    if category=='Moyenne':
        st.header('1. Moyenne : variance connue')
        st.caption('Cours 6 — Distribution de moyennes ; cours 7 — Intervalle de confiance.')
        eq(r'E(\bar X)=\frac1n\sum_i E(X_i)=\mu')
        eq(r'\operatorname{Var}(\bar X)=\frac1{n^2}\sum_i\operatorname{Var}(X_i)=\frac{\sigma^2}{n}')
        st.write('Une combinaison linéaire de variables normales indépendantes est normale.')
        eq(r'\bar X\sim\mathcal N(\mu,\sigma^2/n)\quad\Longrightarrow\quad Z=\frac{\bar X-\mu}{\sigma/\sqrt n}\sim\mathcal N(0,1)')
        st.header('2. Moyenne : variance inconnue')
        st.write('Sous normalité, le théorème de Cochran donne les deux résultats suivants :')
        eq(r'Q=\frac{(n-1)S^2}{\sigma^2}\sim\chi^2_{n-1},\qquad \bar X\ \text{et}\ S^2\ \text{sont indépendantes}.')
        eq(r'T=\frac{Z}{\sqrt{Q/(n-1)}}=\frac{(\bar X-\mu)/(\sigma/\sqrt n)}{\sqrt{S^2/\sigma^2}}=\frac{\bar X-\mu}{S/\sqrt n}\sim t_{n-1}')
        st.write('La loi de Student provient du remplacement de σ par S et de cette indépendance, et non simplement de la petite taille de l’échantillon.')
        st.header('3. Construction des intervalles de confiance')
        for stat,q,se,obs in [('Z',r'z_{1-\alpha/2}',r'\sigma/\sqrt n',r'\sigma/\sqrt n'),('T',r't_{1-\alpha/2;n-1}',r'S/\sqrt n',r's/\sqrt n')]:
            st.subheader('Variance connue' if stat=='Z' else 'Variance inconnue')
            eq(rf'P(-{q}\leq {stat}\leq {q})=1-\alpha')
            eq(rf'P\left(-{q}\leq\frac{{\bar X-\mu}}{{{se}}}\leq {q}\right)=1-\alpha')
            eq(rf'P\left(-{q}({se})\leq\bar X-\mu\leq {q}({se})\right)=1-\alpha')
            eq(rf'P\left(\bar X-{q}({se})\leq\mu\leq\bar X+{q}({se})\right)=1-\alpha')
            eq(rf'IC_{{1-\alpha}}(\mu)=[\bar X-{q}({se});\ \bar X+{q}({se})]')
            st.write('Après observation :')
            eq(rf'\boxed{{IC_{{1-\alpha}}(\mu)=[\bar x-{q}({obs});\ \bar x+{q}({obs})]}}')
        st.subheader('Population non normale')
        eq(r'\frac{\bar X-\mu}{\sigma/\sqrt n}\xrightarrow[n\to\infty]{d}\mathcal N(0,1)')
        eq(r'S^2\xrightarrow[n\to\infty]{p}\sigma^2\quad\Longrightarrow\quad\frac{\bar X-\mu}{S/\sqrt n}\xrightarrow[n\to\infty]{d}\mathcal N(0,1)')
        st.write('Le TCL et le théorème de Slutsky justifient alors des intervalles approximatifs avec les quantiles normaux. La taille nécessaire dépend de la distribution de la population.')
        eq(r'P\left(-z_{1-\alpha/2}\leq\frac{\bar X-\mu}{S/\sqrt n}\leq z_{1-\alpha/2}\right)\approx1-\alpha')
        eq(r'P\left(-z_{1-\alpha/2}\frac S{\sqrt n}\leq\bar X-\mu\leq z_{1-\alpha/2}\frac S{\sqrt n}\right)\approx1-\alpha')
        eq(r'IC_{1-\alpha}(\mu)=[\bar X-z_{1-\alpha/2}S/\sqrt n;\ \bar X+z_{1-\alpha/2}S/\sqrt n]')
        st.write('Après observation :')
        eq(r'IC_{1-\alpha}(\mu)=[\bar x-z_{1-\alpha/2}s/\sqrt n;\ \bar x+z_{1-\alpha/2}s/\sqrt n]')
        mean_examples()
    else:
        st.header('1. Variance empirique corrigée : absence de biais')
        st.caption('Cours 6 — Variance empirique ; cours 7 — Intervalle pour la variance.')
        eq(r'(n-1)S^2=\sum_i(X_i-\mu)^2-n(\bar X-\mu)^2')
        eq(r'E(S^2)=\frac{n\sigma^2-n(\sigma^2/n)}{n-1}=\sigma^2')
        st.write('Cette propriété ne nécessite pas la normalité. La loi exacte suivante, en revanche, la suppose.')
        st.header('2. Loi de la variance empirique')
        eq(r'\sum_i(X_i-\bar X)=0')
        st.write('Le dernier écart est déterminé par les n − 1 autres : la projection sur le sous-espace des écarts a donc n − 1 degrés de liberté.')
        eq(r'\sum_i(X_i-\mu)^2=\sum_i(X_i-\bar X)^2+n(\bar X-\mu)^2')
        eq(r'\sum_i\left(\frac{X_i-\mu}{\sigma}\right)^2\sim\chi^2_n,\qquad \left(\frac{\bar X-\mu}{\sigma/\sqrt n}\right)^2\sim\chi^2_1')
        st.write('Le théorème de Cochran appliqué à cette décomposition orthogonale établit l’indépendance des deux composantes et la loi de la première ; la simple soustraction de deux khi-deux ne suffirait pas.')
        eq(r'Q=\frac{\sum_i(X_i-\bar X)^2}{\sigma^2}=\frac{(n-1)S^2}{\sigma^2}\sim\chi^2_{n-1}')
        st.header('3. Construction de l’intervalle de confiance')
        eq(r'P\left(\chi^2_{\alpha/2;n-1}\leq Q\leq\chi^2_{1-\alpha/2;n-1}\right)=1-\alpha')
        eq(r'P\left(\chi^2_{\alpha/2;n-1}\leq\frac{(n-1)S^2}{\sigma^2}\leq\chi^2_{1-\alpha/2;n-1}\right)=1-\alpha')
        st.write('Les quantités étant positives presque sûrement, prendre les inverses renverse les inégalités.')
        eq(r'P\left(\frac{(n-1)S^2}{\chi^2_{1-\alpha/2;n-1}}\leq\sigma^2\leq\frac{(n-1)S^2}{\chi^2_{\alpha/2;n-1}}\right)=1-\alpha')
        eq(r'IC_{1-\alpha}(\sigma^2)=\left[\frac{(n-1)S^2}{\chi^2_{1-\alpha/2;n-1}};\frac{(n-1)S^2}{\chi^2_{\alpha/2;n-1}}\right]')
        st.write('Après observation :')
        eq(r'\boxed{IC_{1-\alpha}(\sigma^2)=\left[\frac{(n-1)s^2}{\chi^2_{1-\alpha/2;n-1}};\frac{(n-1)s^2}{\chi^2_{\alpha/2;n-1}}\right]}')
        st.write('Pour σ, on prend la racine carrée de chaque borne. Si μ est connue, on utilise plutôt la somme des carrés autour de μ et n degrés de liberté.')
        variance_examples()
    st.info('Avant observation, les bornes sont aléatoires. Après observation, elles sont numériques ; le niveau de confiance décrit la couverture répétée de la procédure.')


def mean_examples():
    from scipy.stats import norm,t
    st.header('4. Applications des TP7 et TP8')
    case=st.selectbox('Exercice de référence', ['TP7 — Exercice 1 : restaurant','TP8 — Exercice 1 a) : salaires, σ connu','TP8 — Exercice 1 c) : salaires, σ inconnu'],key='demo_mean_case')
    n,x,s,dist=(64,120,6,norm) if case.startswith('TP7') else (25,1500,100,t(24) if 'inconnu' in case else norm)
    conf=st.selectbox('Niveau de confiance',[.90,.95,.99],index=1 if n==64 else 0,format_func=lambda x:f'{x:.0%}',key='demo_mean_conf')
    q=dist.ppf((1+conf)/2); se=s/n**.5
    from core.formatting import fmt
    st.write('Population non normale : approximation normale.' if n==64 else 'Population normale : intervalle exact.')
    eq(rf'n={n},\quad\bar x={x},\quad '+(r'\sigma' if 'σ connu' in case else 's')+rf'={s}')
    eq(rf'\alpha={fmt(1-conf)},\quad 1-\alpha/2={fmt((1+conf)/2)}')
    quant=rf't_{{{fmt((1+conf)/2)};{n-1}}}' if 'inconnu' in case else rf'z_{{{fmt((1+conf)/2)}}}'
    eq(rf'{quant}\approx {fmt(q,6)}')
    eq(rf'IC_{{{conf:.0%}}}(\mu)=[{x}-{fmt(q,6)}\times\frac{{{s}}}{{\sqrt{{{n}}}}};\ {x}+{fmt(q,6)}\times\frac{{{s}}}{{\sqrt{{{n}}}}}]'.replace('%',r'\%'))
    eq(rf'\approx[{fmt(x-q*se,4)};\ {fmt(x+q*se,4)}]')

def variance_examples():
    from scipy.stats import chi2
    from core.formatting import fmt
    st.header('4. Applications des TP7 et TP8')
    case=st.selectbox('Exercice de référence',['TP7 — Exercice 3 : sacs d’engrais','TP8 — Exercice 1 e) : salaires'],key='demo_var_case')
    n,v=(20,6.62) if case.startswith('TP7') else (25,10000)
    c=st.selectbox('Niveau de confiance',[.90,.95,.99],index=1,format_func=lambda x:f'{x:.0%}',key='demo_var_conf')
    a=1-c; lo,hi=chi2.ppf([a/2,1-a/2],n-1); l,u=(n-1)*v/hi,(n-1)*v/lo
    eq(rf'n={n},\quad s^2={fmt(v)},\quad \nu={n-1}')
    eq(rf'\chi^2_{{{fmt(a/2)};{n-1}}}\approx{fmt(lo,6)},\quad\chi^2_{{{fmt(1-a/2)};{n-1}}}\approx{fmt(hi,6)}')
    eq(rf'IC_{{{c:.0%}}}(\sigma^2)=\left[\frac{{{n-1}\times{fmt(v)}}}{{{fmt(hi,6)}}};\frac{{{n-1}\times{fmt(v)}}}{{{fmt(lo,6)}}}\right]'.replace('%',r'\%'))
    eq(rf'\approx[{fmt(l,4)};\ {fmt(u,4)}]')
    eq(rf'IC_{{{c:.0%}}}(\sigma)\approx[{fmt(l**.5,4)};\ {fmt(u**.5,4)}]'.replace('%',r'\%'))
