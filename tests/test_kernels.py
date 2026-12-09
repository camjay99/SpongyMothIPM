import torch
import pytest

import SpongyMothIPM.kernels as kernels
from SpongyMothIPM.config import Config
import SpongyMothIPM.util as util

@pytest.mark.parametrize("life_stage",
                          [('prediapause'),
                           ('postdiapause'),
                           ('first_instar'),
                           ('second_instar'),
                           ('third_instar'),
                           ('fourth_instar'),
                           ('male_late_instar'),
                           ('female_late_instar'),
                           ('male_pupae'),
                           ('female_pupae'),
                           ('adult')])
def test_eigenvalue(life_stage, temp, request):
    """Test if eigenvalue of the projection kernel is 1, indicating
       that population sizes neither grow nor shrink during
       individual growth."""
    # Get parametrized fixtures
    life_stage = request.getfixturevalue(life_stage)
    # Run test
    kernel = life_stage.build_kernel([temp]).detach()
    eigvals = torch.linalg.eigvals(kernel)
    eigvals = eigvals.abs()
    assert eigvals.max() == pytest.approx(1)

# Diapause kernel is tested separately due to potentially long
# eigenvalue calculations. Here we more weakly test that 
# all columns of 2D kernel sum to one.
def test_eigenvalue_diapause(diapause, temp):
    kernel = diapause.build_kernel([temp]).detach()
    col_sums = kernel.sum(dim=1)
    print(kernel.sum())
    torch.testing.assert_close(col_sums, torch.ones(col_sums.shape)) 
    

@pytest.mark.parametrize("life_stage",
                          [('prediapause'),
                           ('postdiapause'),
                           ('first_instar'),
                           ('second_instar'),
                           ('third_instar'),
                           ('fourth_instar'),
                           ('male_late_instar'),
                           ('female_late_instar'),
                           ('male_pupae'),
                           ('female_pupae'),
                           ('adult')])
def test_lower_triangular(life_stage, temp, request):
    """Test if projection kernels are lower trianguler, indicating
       that development only happens in one direction (i.e., there
       is no regression in development)."""
    # Get parametrized fixtures
    life_stage = request.getfixturevalue(life_stage)
    # Run test
    kernel = life_stage.build_kernel([temp]).detach()
    torch.testing.assert_close(kernel, torch.tril(kernel)) 

def _dense_kernel_from_banded(kernel, n_bins_I, m_bins_I, n_bins_D, m_bins_D):
    """Expands Diapause's banded, source-indexed kernel into the full dense
    (N, N) transition matrix it implies.

    `kernel[source, k]` is the probability of moving from `source` by the
    offset associated with `k`, where `k` iterates (i, d) in
    `(m_bins_I, m_bins_D)` order and corresponds to an I/D offset of
    `(m_bins_I-1-i, m_bins_D-1-d)` bins (see Diapause.init_kernel_helpers and
    Diapause._transform_pop). This mirrors that indexing to place each
    source's probabilities at dense[dest, source].
    """
    N = n_bins_I*n_bins_D
    dense = torch.zeros((N, N), dtype=kernel.dtype)
    k = 0
    for i in range(m_bins_I):
        for d in range(m_bins_D):
            offset = (m_bins_I-1-i)*n_bins_D + (m_bins_D-1-d)
            sources = torch.arange(N - offset)
            dense[sources + offset, sources] = kernel[sources, k]
            k += 1
    return dense

@pytest.mark.parametrize("n_bins_I,m_bins_I,n_bins_D,m_bins_D",
                          [(8, 3, 7, 3),
                           (10, 2, 10, 2),
                           (6, 4, 9, 2),
                           (12, 3, 5, 1),
                           (5, 1, 5, 1),
                           (9, 5, 9, 5)])
def test_diapause_banded_matches_dense(config, n_bins_I, m_bins_I,
                                       n_bins_D, m_bins_D, temp):
    """Diapause.project_pop uses a banded (m_bins_I x m_bins_D)
    approximation of the true (N, N) projection kernel to save memory and
    computation. This should reproduce a brute-force dense projection exactly
    (up to floating point error), since the kernel is genuinely ~0 outside
    the retained band; it is not merely close."""
    with torch.no_grad():
        stage = kernels.Diapause(config,
                                 n_bins_I=n_bins_I, m_bins_I=m_bins_I,
                                 n_bins_D=n_bins_D, m_bins_D=m_bins_D)
        torch.manual_seed(0)
        pop = torch.rand(n_bins_I*n_bins_D, dtype=config.dtype)

        # Source-indexed kernel straight from build_kernel, before any
        # row-gathering project_pop applies to align it with destinations.
        kernel = stage.build_kernel([temp]).detach()
        dense = _dense_kernel_from_banded(kernel, n_bins_I, m_bins_I,
                                          n_bins_D, m_bins_D)
        expected = dense @ pop

        stage._pop = pop.clone()
        stage.project_pop([temp])

        torch.testing.assert_close(stage._pop, expected, atol=1e-5, rtol=1e-5)

# def test_transfer():
#     pop0 = main.LnormPDF(main.xs, torch.tensor(0.90), torch.tensor(1.1))
#     pop1 = main.LnormPDF(main.xs, torch.tensor(0.4), torch.tensor(1.1))
#     pop0_new, transfers = main.get_transfers(pop0)
#     pop1_new = main.add_transfers(pop1, transfers)
#     old_pop_total = torch.sum(pop0) + torch.sum(pop1)
#     new_pop_total = torch.sum(pop0_new) + torch.sum(pop1_new)
#     assert old_pop_total == pytest.approx(new_pop_total)

# def test_transfer_diapause():
#     # Population 0
#     pop0_I = main.LnormPDF(main.from_x, torch.tensor(0.3), torch.tensor(1.1))
#     pop0_D = main.LnormPDF(main.to_x, torch.tensor(0.9), torch.tensor(1.1))
#     pop0 = torch.flatten(pop0_I * pop0_D)
#     # Population 1
#     pop1_I = main.LnormPDF(main.from_x, torch.tensor(0.4), torch.tensor(1.1))
#     pop1_D = main.LnormPDF(main.to_x, torch.tensor(0.6), torch.tensor(1.1))
#     pop1 = torch.flatten(pop1_I * pop1_D)
#     # Test transfers
#     pop0_new, transfers = main.get_transfers_diapause(pop0)
#     pop1_new = main.add_transfers_diapause(pop1, transfers)
#     old_pop_total = torch.sum(pop0) + torch.sum(pop1)
#     new_pop_total = torch.sum(pop0_new) + torch.sum(pop1_new)
#     assert old_pop_total == pytest.approx(new_pop_total)