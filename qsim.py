
import numpy as np
import scipy.linalg as linalg
import scipy.sparse as sparse
from scipy.sparse.linalg import eigsh
from math import pi

hbar = 6.63e-34/(2*pi)

def SE1D(xrange:tuple[float,float], mass: float, potential, N = 1000, k=10):
    """
    Numerical approximation of the energy eigenvalues and eigenfunctions of the 1D Schrodinger's Equation
    It approximates the wavefunctions by discretizing and bounding the space to certain values

    Parameters:
    xrange: tuple[float,float]
        The range of x
    mass : float
        Mass of the particle
    potential : Callable 
        The potential function for the SE. Must take in values of position and return a float
    N : int
        The resolution of the discretized space. Default to 1000
    k : int
        Returns the first k energy and wavefunctions. Default to 10
    
    Returns:
        The eigenvalues and eigenfunctions of the Schrodinger Equation
    """

    # Transforming coordinate x to dimensionless y
    xmin,xmax = xrange
    if xmin >= xmax:
        raise ValueError("The value of xmin must be smaller than xmax")
    L = xmax - xmin
    dy = 1/N
    y = np.linspace(0,1,N+1)
    mL2V = lambda y: mass*(L**2)*potential(xmin+y*L)/(hbar**2)

    # building the Hamiltonian Matrix
    main_diagonal = 1/dy**2 + mL2V(y)[1:-1]
    side_diagonal = (-1/2)/dy**2 * np.ones(len(main_diagonal)-1)

    # solutions
    mL2E, psiy= linalg.eigh_tridiagonal(main_diagonal,side_diagonal)
    energies = mL2E*(hbar**2)/(mass*L**2)
    wavefunctions = psiy

    return energies, wavefunctions

def SE2D(xyrange: tuple[float,float], mass: float, potential, N = 100, k=10):# -> tuple[Any | NDArray[float64], Any | ndarray[_AnyShape, dt...:
    """
    Numerical approximation of the energy eigenvalues and eigenfunctions of the 2D Schrodinger's Equation
    It approximates the wavefunctions by discretizing and bounding the space to certain values

    Parameters:
    xrange : tuple[min,max]
        The min and the max of x
    yrange : tuple[min,max]
        The min and the max of y
    mass : float
        Mass of the particle
    potential : Callable
        The potential function for the SE. Must take in values of position and return a float
    N : int
        The resolution of the discretized space. Default to 1000
    k : int
        Returns the first k energy levels. Default to 10
    
    Returns:
        The eigenvalues and eigenfunctions of the Schrodinger Equation
    """
    
    xymin, xymax = xyrange
    L = xymax-xymin
    X,Y = np.meshgrid(np.linspace(0,1,N,dtype=float),(np.linspace(0,1,N,dtype=float))) # xy coords
    V = mass*L**2*potential(xymin+L*X,xymin+L*Y)/(hbar**2) # normalised potentials matrix

    diag = np.ones([N]) # dx, dy
    diags = np.array([diag,-2*diag,diag])

    D = sparse.spdiags(diags, np.array([-1,0,1]), N,N) # one dimensional H matrix
    T = (-1/2)*sparse.kronsum(D,D) # two dimensional H matrix
    U = sparse.diags(V.reshape(N**2),(0))
    H = T+U

    eigenvalues, eigenvectors = eigsh(H,k=k,which="SM")
    energies = eigenvalues*(hbar**2)/(mass*L**2)
    wavefunctions = [eigenvector.reshape((N,N)) for eigenvector in eigenvectors.T]
    return energies, wavefunctions

def SE3D(xyzrange: tuple[float,float], mass: float, potential, N=10, k=10):

    """
    Warning: Not GPU accelerated. Computationally intensive. May cause memory issues. Not recommended to implement in real code.

    Numerical approximation of the energy eigenvalues and eigenfunctions of the 3D Schrodinger's Equation
    It approximates the wavefunctions by discretizing and bounding the space to certain values

    Parameters:
    xrange : tuple[min,max]
        The min and the max of x
    yrange : tuple[min,max]
        The min and the max of y
    mass : float
        Mass of the particle
    potential : Callable
        The potential function for the SE. Must take in values of position and return a float
    N : int
        The resolution of the discretized space. Default to 1000
    k : int
        Returns the first k energy levels. Default to 10
    
    Returns:
        The eigenvalues and eigenfunctions of the Schrodinger Equation
    """

    # defines the triple kronecker sum
    def kron_sum3(A, B, C):
        IA = sparse.eye(A.shape[0])
        IB = sparse.eye(B.shape[0])
        IC = sparse.eye(C.shape[0])

        return (
            sparse.kron(sparse.kron(A, IB), IC) +
            sparse.kron(sparse.kron(IA, B), IC) +
            sparse.kron(sparse.kron(IA, IB), C)
        )

    # setting up the dimensions
    xyzmin, xyzmax = xyzrange
    L = xyzmax-xyzmin
    X,Y,Z = np.meshgrid(
        np.linspace(0,1,N,dtype=float),
        np.linspace(0,1,N,dtype=float),
        np.linspace(0,1,N,dtype=float)
    )
    V = mass*L**2*potential(xyzmin+L*X,xyzmin+L*Y,xyzmin+L*Z)/(hbar**2)

    # building the 1D laplacian
    diag = np.ones([N])
    diags = np.array([diag,-2*diag,diag])
    D = sparse.spdiags(diags, np.array([-1,0,1]), N,N)

    # transforming to 3D
    T = (-1/2)*kron_sum3(D,D,D)
    U = sparse.diags(V.reshape(N**3),(0))
    # builds the Hamiltonian matrix
    H = T+U

    # evaluates the eigenvalues and eigenvectors (the bottle neck of the algorithm)
    eigenvalues, eigenvectors = eigsh(H,k=k,which="SM")
    energies = eigenvalues*(hbar**2)/(mass*L**2)
    wavefunctions = [eigenvector.reshape((N,N,N)) for eigenvector in eigenvectors.T]
    return energies, wavefunctions