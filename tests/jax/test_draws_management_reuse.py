from __future__ import annotations

import numpy as np
import pandas as pd

from biogeme.database import Database
from biogeme.draws import DrawsManagement
from biogeme.expressions import Draws, MonteCarlo
from biogeme.model_elements import ModelElements, RegularAdapter


def test_populated_draws_management_is_not_regenerated():
    database = Database(
        'draws_reuse', pd.DataFrame({'x': [1.0, 2.0, 3.0]}), use_jit=False
    )
    manager = DrawsManagement(sample_size=3, number_of_draws=8)
    manager.generate_draws({'omega': 'NORMAL'}, ['omega'])
    original = manager.draws.copy()

    model_elements = ModelElements.from_expression_and_weight(
        log_like=MonteCarlo(Draws('omega', 'NORMAL')),
        weight=None,
        adapter=RegularAdapter(database=database),
        draws_management=manager,
        use_jit=False,
    )

    assert model_elements.draws_management is manager
    np.testing.assert_array_equal(manager.draws, original)
