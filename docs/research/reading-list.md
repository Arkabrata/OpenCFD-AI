# Reading list

Read in this order. Each entry lists the questions you should be able to answer
afterwards; write your own notes under each one as you go. Notes must be in your own words.
No copying from papers.

## Foundations

1. **Schäfer & Turek (1996)**, *Benchmark computations of laminar flow around a cylinder*.
   - What do 2D-1, 2D-2 and 2D-3 measure, and why is the cylinder off-centre?
   - How were the acceptance intervals obtained?

2. **Raissi, Perdikaris & Karniadakis (2019)**, *Physics-informed neural networks*, J. Comput. Phys. 378.
   - How is a PDE residual turned into a loss? What role does automatic differentiation play?
   - Why do PINNs need a separate optimisation for every new parameter or geometry?

3. **Lu, Jin, Pang, Zhang & Karniadakis (2021)**, *DeepONet*, Nature Machine Intelligence 3.
   - What is an operator, as opposed to a function? What are the branch and trunk networks?

## Neural operators

4. **Li et al. (2021)**, *Fourier Neural Operator for Parametric PDEs*, ICLR. arXiv:2010.08895.
   - Write out one Fourier layer. Why are the weights complex? Why truncate modes?
   - What does "discretisation invariance" claim, and what does it *not* guarantee?
   - How does the paper handle non-periodic boundaries (padding)?

5. **Kovachki et al. (2023)**, *Neural Operator: Learning Maps Between Function Spaces*, JMLR 24.
   - The kernel-integral view of neural operators. How is FNO a special case?

6. **Li et al. (2021/2024)**, *Physics-Informed Neural Operator*, arXiv:2111.03794.
   - Data loss versus PDE loss. How are derivatives computed (spectral, finite difference, autograd)?
   - What is instance-wise fine-tuning, and when is it useful?

## Baselines and honest evaluation

7. **Thuerey, Weißenow, Prantl & Hu (2020)**, *Deep learning methods for RANS simulations of airfoil flows*, AIAA J. 58.
8. **Gupta & Brandstetter (2022)**, *Towards multi-spatiotemporal-scale generalized PDE modeling* (PDEArena).
   - Why are modern U-Nets strong baselines against FNO?
9. **McGreivy & Hakim (2024)**, *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related PDEs*, Nature Machine Intelligence.
   - Which reporting practices inflate results? How does our protocol avoid each one?

## Physics-informed training pathologies

10. **Wang, Teng & Perdikaris (2021)**, *Understanding and mitigating gradient flow pathologies in PINNs*, SIAM J. Sci. Comput.
11. **Krishnapriyan et al. (2021)**, *Characterizing possible failure modes in physics-informed neural networks*, NeurIPS.

## Transient rollouts

12. **Brandstetter, Worrall & Welling (2022)**, *Message Passing Neural PDE Solvers*, ICLR (the pushforward trick).
13. **Lippe et al. (2023)**, *PDE-Refiner*, NeurIPS.

## Geometry and later phases

14. **Li et al. (2023)**, *Geo-FNO*, JMLR; **Li et al. (2023)**, *GINO*, NeurIPS.
15. **Cao (2021)**, *Choose a Transformer: Fourier or Galerkin*, NeurIPS; **Hao et al. (2023)**, *GNOT*, ICML; **Wu et al. (2024)**, *Transolver*, ICML.
16. **Pfaff et al. (2021)**, *Learning Mesh-Based Simulation with Graph Networks* (MeshGraphNets), ICLR.

## Datasets (licences to be verified before use)

- **PDEBench**: Takamoto et al. (2022), NeurIPS Datasets & Benchmarks.
- **AirfRANS**: Bonnet et al. (2022), NeurIPS Datasets & Benchmarks.
