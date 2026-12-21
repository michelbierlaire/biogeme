from pathlib import Path


REPORT = (
    Path(__file__).resolve().parents[2]
    / 'reports/latent_book/latent_book_rev.tex'
)


def test_unified_sequential_estimation_subsection():
    source = REPORT.read_text()
    subsection = '\\subsection{Sequential estimation: posterior and prior integration}'
    assert subsection in source
    assert source.index(subsection) < source.index(
        '\\subsection{Standard errors and inference}'
    )
    for expected in [
        '\\label{sec:sequential_estimation}',
        '\\label{eq:seq_factorization}',
        '\\label{eq:seq_bayes}',
        '\\label{eq:seq_posterior_estimator}',
        '\\label{eq:seq_posterior_implementation}',
        '\\label{eq:seqx_prior_probability}',
        '\\label{eq:seqx_estimator}',
        'choice\\_first\\_stage\\_parameters',
        'pseudo-true',
        'no universal efficiency ranking',
        '\\paragraph{Consistency and efficiency.}',
        'It can be shown that',
        '\\cite{RaveDaziYaneBoldOrtu10}',
        'internal, unpublished note \\texttt{proofs.tex}',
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
    assert section.index('eq:murphy_topel_general') < section.index(
        'eq:posterior_mt'
    )
    assert 'posterior-integrated SEQ is not covered' not in section
