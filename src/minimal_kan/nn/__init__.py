"""minimal_kan.nn: KAN layers and networks on ``minimal_kan.basis``.

    edge_spec  -- EdgeSpec (generating space, grid, parametrisation of one edge)
    layer      -- KANLayer (heterogeneous edges, 'coef'/'nodal', optional base term)
    model      -- KAN (stack of layers)
    kan_linear -- KANLinear (efficient-kan signature, regularization_loss, refine)
    init       -- InitConfig and initialisation schemes

Mapping from the former ``core``/``kan2`` layers: docs/migration/nn.md.
"""
from .edge_spec import PARAMS, EdgeSpec, edge_grid, group_edges
from .init import INIT_LAYOUTS, INIT_SCHEMES, InitConfig, project_to_basis, reference_functions
from .kan_linear import KANLinear, make_generating
from .layer import BASE_INITS, KANLayer
from .model import KAN

__all__ = [
    "EdgeSpec", "PARAMS", "edge_grid", "group_edges",
    "KANLayer", "BASE_INITS", "KAN", "KANLinear", "make_generating",
    "InitConfig", "INIT_SCHEMES", "INIT_LAYOUTS", "reference_functions", "project_to_basis",
]
