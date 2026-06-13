# Data and Features

## ROOT Branches

The following branches are read from the ROOT TTree. Unless noted, arrays of length `N_cells` describe cells within one cluster.

| Branch | Unit / Type | Physical Meaning |
|--------|-------------|------------------|
| `cell_energies_front` | MeV → GeV | Deposited energy in the front layer (interaction side) |
| `cell_energies_back` | MeV → GeV | Deposited energy in the back layer |
| `cell_x`, `cell_y` | length | In-plane cell coordinates |
| `imodx`, `jmody` | integer index | Module grid indices for geometry/type lookup |
| `sig_flux_entry_x`, `sig_flux_entry_y` | length | Transverse entry coordinates; used as cluster seed |
| `sig_flux_prod_vertex_z` | length | Signal production vertex z; used in presel cuts |
| `total_energy` | MeV → GeV | Cluster total deposited energy; CLS global feature |
| `sig_flux_eTot` | GeV | **Supervision target:** truth total signal energy |

## Units

- `cell_energies_front/back` and `total_energy` are MeV in ROOT; converted to GeV with `1e-3`
- `sig_flux_eTot` is already in GeV
- Model output `pred` is in GeV and compared directly to `sig_flux_eTot`

## Cell Token (8-D)

| Dim | Variable | Physical Meaning |
|-----|----------|------------------|
| 1 | `cell_energies_total` | Front + back deposited energy (GeV) |
| 2 | `cell_energies_front` | Front-layer deposit (GeV); longitudinal shower info |
| 3 | `cell_energies_back` | Back-layer deposit (GeV) |
| 4 | `rel_cell_x` | Transverse x offset relative to seed |
| 5 | `rel_cell_y` | Transverse y offset relative to seed |
| 6 | `rel_cell_dist` | Transverse distance to seed; shower lateral extent |
| 7 | `imodx` | Module x grid index |
| 8 | `jmody` | Module y grid index |

Seed coordinates come from `sig_flux_entry_x/y`.

## CLS Token (3-D)

| Dim | Variable | Physical Meaning |
|-----|----------|------------------|
| 1 | `total_energy_gev` | Cluster total deposited energy (GeV) |
| 2 | `seed_entry_x` | Signal entry x coordinate |
| 3 | `seed_entry_y` | Signal entry y coordinate |

CLS token provides cluster-level context beyond cell-sequence attention.

## Collate

| Concept | Meaning |
|---------|---------|
| Dynamic padding | Pad each batch to its max cell count |
| `cell_mask` | Marks real cells vs padding placeholders |
| `max_cells_cap` | Max cells kept per cluster; truncates large showers |

## Related Code

- `src/data/root_dataset.py`
- `src/data/features.py`
- `src/data/collate.py`
- `src/data/event_io.py`
