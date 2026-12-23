from pathlib import Path

REPORT = Path(__file__).resolve().parents[2] / 'reports/latent_book/latent_book_rev.tex'


def test_unified_sequential_estimation_subsection():
    source = REPORT.read_text()
    subsection = '\\subsection{Sequential estimation: reducing optimization complexity}'
    assert subsection in source
    implementation = '\\subsection{Implementation in Biogeme}'
    assert source.index(subsection) < source.index(
        '\\subsection{Standard errors and inference}'
    )
    assert source.index(implementation) < source.index('\\section{A case study}')
    theory = source[
        source.index('\\section{Hybrid choice models}') : source.index(implementation)
    ]
    assert 'Biogeme' not in theory
    assert 'biogeme' not in theory
    for expected in [
        '\\label{sec:sequential_estimation}',
        '\\label{eq:seq_factorization}',
        '\\label{eq:seq_bayes}',
        '\\label{eq:seq_posterior_estimator}',
        '\\label{eq:seq_posterior_implementation}',
        '\\label{eq:seqx_prior_probability}',
        '\\label{eq:seqx_estimator}',
        '\\label{sec:biogeme_implementation}',
        'choice\\_first\\_stage\\_parameters',
        'pseudo-true',
        'efficiency ranking is case-specific',
        'lighter choice-stage objective',
        '\\paragraph{Consistency and efficiency.}',
        'It can be shown that',
    ]:
        assert expected in source
    assert '\\paragraph{Consistency.}' not in source
    assert '\\paragraph{Efficiency.}' not in source
    assert '\\label{eq:seqx_conditional_independence}' not in source


def test_standard_errors_are_organized_around_two_stage_expansion():
    source = REPORT.read_text()
    start = source.index('\\subsection{Standard errors and inference}')
    end = source.index('\\section{A case study}', start)
    section = source[start:end]
    for expected in [
        '\\label{eq:two_stage_expansion}',
        '\\label{eq:murphy_topel_general}',
        '\\label{eq:posterior_mt}',
        '\\label{eq:posterior_mt_information}',
        'finite-difference',
        'loaded first stage',
        'Monte Carlo variability',
        'two-stage bootstrap',
        'panel',
        'H06',
    ]:
        assert expected in section
    assert section.index('eq:two_stage_expansion') < section.index(
        'eq:murphy_topel_general'
    )
    assert section.index('eq:murphy_topel_general') < section.index('eq:posterior_mt')
    assert 'SEQ-Post is not covered' not in section
