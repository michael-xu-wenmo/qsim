
import matplotlib.pyplot as plt
import numpy as np
from math import pi
from skimage import measure
import qsim
import os


def test1D():

    #V = lambda x: 1000*np.exp(-(x-0.7)**2 / 2*(0.5**2))
    V = lambda x: 1/2*x**2
    N = 1000
    xmin, xmax = -10, 10
    xs = np.linspace(xmin,xmax,N-1)
    xrange = (xmin,xmax)
    energies, wavefunctions = qsim.SE1D(xrange,1,V,N=N)

    # normalisation check
    for i in range(1,len(wavefunctions)+1):
        P = wavefunctions[i-1]**2
        devi = (P.sum() - 1.0)*100
        if devi >= 3:
            print(f"Warning: Wavefunction {i} faild to normalise ({devi:.2f}% deviation)")

    fig1 = plt.figure()
    fig2 = plt.figure()
    # wavefunctions
    wavefuncplot = fig1.add_subplot(1,2,1)
    wavefuncplot.set_xlabel("x")
    wavefuncplot.set_ylabel("psi")
    wavefuncplot.set_title("wavefunctions")
    for i in range(4):
        wavefuncplot.plot(xs, wavefunctions.T[i], label = i)
    wavefuncplot.legend()
    
    # probability density
    pdplot = fig1.add_subplot(1,2,2)
    pdplot.set_xlabel("x")
    pdplot.set_ylabel("Prob Density")
    pdplot.set_title("Probability Density")
    for i in range(4):
        pdplot.plot(xs, wavefunctions.T[i] ** 2)
    
    # potential energy
    vplot = fig2.add_subplot(1,2,1)
    vplot.set_xlabel("x")
    vplot.set_ylabel("energy")
    vplot.set_title("Potential energy")
    vplot.plot(xs,V(xs))

    # energy levels
    eplot = fig2.add_subplot(1,2,2)
    eplot.set_ylabel("$energy/\\hbar^2$")
    eplot.set_title("Energy levels")
    eplot.bar(np.arange(0,10,1),energies[:10])
    
    directoryName = "SE1D"
    directory = directoryName
    count = 1
    while os.path.exists(directory):
        print(f'Directory "{directory}" already exists - Renaming to "{directoryName}({count})"')
        directory = f"{directoryName}({count})"
        count += 1
    os.mkdir(directory)
    fig1.savefig(f"{directory}/wavefunctions.png")
    fig2.savefig(f"{directory}/energies.png")

def test2D():

    # potential energies
    V_swell = lambda x,y: 0*x*y
    V_rwell = lambda x,y: x**2+y**2
    V_atom = lambda x,y: -(1.602e-19**2)/(4*pi*8.854*(x**2+y**2)**0.5+1e-10)
    V_any = lambda x,y: x+y
    V_barrier = lambda x,y: 1000*np.exp(-(x)**2 / 2*(2**2))
    def V_slit(x,y):
        field = np.zeros_like(x)
        field[field.shape[1]//3] = np.full_like(field[field.shape[1]//3],100)
        field[field.shape[1]//3][field.shape[0]//2] = 0
        return field
    potential = V_barrier

    xmin, xmax = -100,100
    N = 100

    directoryName = "SE2D"
    directory = directoryName
    count = 1
    while os.path.exists(directory):
        print(f'Directory "{directory}" already exists - Renaming to "{directoryName}({count})"')
        directory = f"{directoryName}({count})"
        count += 1
    os.mkdir(directory)

    xs = np.linspace(xmin,xmax,N)
    ys = np.linspace(xmin,xmax,N)
    xx,yy = np.meshgrid(xs,ys)
    nrange = (xmin,xmax)

    fig = plt.figure()
    pplot = fig.add_subplot(projection='3d')
    pplot.set(xlabel="x",ylabel="y",zlabel="energy",title="potential")
    pplot.plot_surface(xx,yy,potential(xx,yy),cmap="cool")
    fig.savefig(f"{directory}/potential.png")

    energies, wavefunctions = qsim.SE2D(nrange,1,potential,N,k=20)

    # normalisation check
    for i in range(1,len(wavefunctions)+1):
        P = wavefunctions[i-1]**2
        devi = (P.sum() - 1.0)*100
        if devi >= 3:
            print(f"Warning: Wavefunction {i} faild to normalise ({devi:.2f}% deviation)")

    # wavefunction plots
    for i in range(len(wavefunctions)):
        fig = plt.figure()
        wavefuncplot = fig.add_subplot(projection='3d')
        wavefuncplot.set(xlabel="x",ylabel="y",zlabel="psi",title=f'{i+1}')
        fig.text(1,1,f"{energies[i]}")
        wavefuncplot.plot_surface(xx,yy,wavefunctions[i],alpha=0.5,cmap="cool")
        fig.savefig(f"{directory}/wavefunction{i+1}")
    
    # energy plots
    fig = plt.figure()
    eplot= fig.add_subplot()
    eplot.bar(np.arange(1,len(energies)+1,1), energies)
    fig.savefig(f"{directory}/energies.png")

def compute_iso_level(pdf_values, target_mass=0.9):
    """
    pdf_values : 3D array of probability density values
    target_mass : probability mass to include (e.g. 0.9)
    """

    flat = pdf_values.flatten()

    # sort densities high → low
    sorted_vals = np.sort(flat)[::-1]

    # cumulative probability
    cumulative = np.cumsum(sorted_vals)

    # normalize integral (since grid approximates integral)
    cumulative /= cumulative[-1]

    # find threshold
    idx = np.searchsorted(cumulative, target_mass)

    iso_level = sorted_vals[idx]

    return iso_level

def test3D():
    V_box = lambda x,y,z: x*0
    V_atom = lambda x,y,z: -(1.602e-19**2)/(4*pi*8.854*(x**2+y**2+z**2)**0.5+1e-10)
    
    potential = V_box
    mass = 1
    xmin, xmax = -10,10
    N = 20
    k = 20

    directoryName = "SE3D"
    directory = directoryName
    count = 1
    while os.path.exists(directory):
        print(f'Directory "{directory}" already exists - Renaming to "{directoryName}({count})"')
        directory = f"{directoryName}({count})"
        count += 1
    os.mkdir(directory)

    x = np.linspace(xmin,xmax,N)
    y = np.linspace(xmin,xmax,N)
    z = np.linspace(xmin,xmax,N)
    nrange = (xmin,xmax)

    energies , wavefunctions = qsim.SE3D(nrange,mass,potential,N,k=k)

    # normalisation check
    for i in range(1,len(wavefunctions)+1):
        P = wavefunctions[i-1]**2
        devi = (P.sum() - 1.0)*100
        if devi >= 3:
            print(f"Warning: Wavefunction {i} faild to normalise ({devi:.2f}% deviation)")

    # energies
    fig = plt.figure()
    eplot= fig.add_subplot()
    bars = eplot.bar(np.arange(1,len(energies)+1,1), energies)
    eplot.bar_label(bars)
    fig.savefig(f"{directory}/energies.png")
    
    for i in range(len(wavefunctions)):
        P = wavefunctions[i]**2

        iso_level = compute_iso_level(P)

        # Extract isosurface
        verts, faces, normals, values = measure.marching_cubes(P, level=iso_level)

        # Convert voxel coordinates to physical coordinates
        verts[:,0] = x[0] + verts[:,0]*(x[-1]-x[0])/N
        verts[:,1] = y[0] + verts[:,1]*(y[-1]-y[0])/N
        verts[:,2] = z[0] + verts[:,2]*(z[-1]-z[0])/N

        # Plot
        fig = plt.figure(figsize=(8,6))
        ax = fig.add_subplot(111, projection='3d')

        ax.plot_trisurf( verts[:,0], verts[:,1], faces, verts[:,2], cmap='viridis',lw=0.5)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"Wavefunction {i+1}")

        fig.savefig(f"{directory}/wavefunction{i+1}.png")

if __name__ == "__main__":
    import time
    start = time.time()
    test3D()
    end = time.time()
    print(f"Took {round(end-start,2)}s to run")