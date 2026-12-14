This is a script solving the 3D-Schroedinger equation for bound nuclear states. It uses a matrix-free LOPBCG method to find the eigenstates of the Schroedinger equation. 
The simulator includes the nuclear potential, nuclear spin-orbit effects, and the possibility to simulate coulomb repulsion between protons. 
Default grid is a standard cartesian grid, the user may also choose non-linear grids based on various functions, current available grids follow Gaussian distribution, Poisson distribution the WS-potential function and the HO-potential.
Currently the possible potential structures follow the WS-function, deformed versions are possible by varying the beta-02 parameter which deforms the WS-potential to have a oblate or prolate shape.

The script finds quantum numbers n,l,j,m_j for each state, it also finds energy in MeV and the spin-up and spin-down weight in the wavefunction spinor. These results are stored in a .CSV file, states are also organized accorind to energy and quantum numbers in a plotted figure.
Orbitals are also plotted visually, showing probability densities in the 3D-grid in which the solver works, all points with more than 15% of the max probability are shown. A 2D cutout where z=0 is also shown.
Along probability density the script also plots the real part of the spin-up component, with the sign of the component colour coded, here are also shown the 3D-plot and 2D-cutout.
For documentation purposes each simulation also returns plots giving information about the potential and grid used for the specific run, as well as time consumption for different stages of the run.
