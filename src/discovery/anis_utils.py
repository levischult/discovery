import jax.numpy as jnp
import numpy as np
import healpy as hp
import pickle as pkl
import astropy.constants as apyconst
import matplotlib.pyplot as plt

# Utility functions for other methods
def spherical2cartesian(theta, phi):
    """Convert spherical coordinates to unit-radius Cartesian coordinates.

    This function takes spherical coordinates (theta, phi) and converts them
    to Cartesian coordinates (x, y, z) on the unit sphere.

    This function supports array inputs for theta and phi.

    Parameters
    ----------
    theta : float or array_like
        The polar angle in radians.
    phi : float or array_like
        The azimuthal angle in radians.

    Returns
    -------
    jnp.ndarray
        The coordinates in an array of shape (..., 3)
    """
    x = jnp.sin(theta) * jnp.cos(phi)
    y = jnp.sin(theta) * jnp.sin(phi)
    z = jnp.cos(theta)
    return jnp.array([x, y, z]).T

def cartesian2spherical(pos):
    """Convert Cartesian coordinates to spherical coordinates.

    This function takes Cartesian coordinates (x, y, z) and converts them
    to spherical coordinates (theta, phi). This function supports vectorized
    inputs for pos.

    Parameters
    ----------
    pos : array_like
        The Cartesian coordinates. Shape (N, 3)

    Returns
    -------
    tuple
        The spherical coordinates (theta, phi). Both are of shape (N,)
    """

    x, y, z = pos.T
    r = jnp.sqrt(x**2 + y**2 + z**2)

    theta = jnp.arccos(z / r)
    phi = jnp.arctan2(y, x) % (2 * jnp.pi)

    return theta, phi


def pairs2matrix(M):
    # M has (npairs, N) -> return Mp with (N, npsr, npsr)
    npair = M.shape[0] # number of pairs
    nbasis = M.shape[1] # number of basis functions
    npsr = int(jnp.sqrt(0.25 + 2*npair) - 0.5) # Smaller root of quadratic formula

    Mprime = jnp.zeros((npsr, npsr, nbasis))
    a,b = jnp.triu_indices(npsr, k=0)
    Mprime = Mprime.at[a, b, :].set(M)
    Mprime = Mprime.at[b, a, :].set(M)

    return Mprime


def matrix2pairs(M):
    # M has shape (npsr, npsr, N) -> return Mp with (npairs, N)
    npsr = M.shape[1]
    nbasis = M.shape[-1]
    npair = npsr*(npsr+1)//2

    Mprime = jnp.zeros((npair, nbasis))
    a,b = jnp.triu_indices(npsr, k=0)
    Mprime = Mprime.at[:, :].set(M[a, b, :])

    return Mprime

def plot_pulsars(dataset, highlight=None, returnphitheta=False):
    '''
    plots pulsar positions from a dataset pkl 
    if you want to save the pulsar positions, set returnphitheta=True
    
    inputs:
    dataset (str): path to dataset
    highlight (list): list of pulsar names as strings

    outputs:
    psrphis (array): phi of pulsars
    psrthetas (array): theta of pulsars

    usage:
    psrphis, psrthetas = pulsarphitheta('location/of/dataset.pkl')
    '''
    # bringing in pulsars 
    try:
        with open(dataset , 'rb') as ff:
            psrs1 = pkl.load(ff)
    except TypeError:
        psrs1 = dataset # LSS if the dataset is already a list of pulsars, just use it directly
    # LSS getting psr locations
    psrphis = np.array([psr.phi for psr in psrs1])
    psrthts = np.array([psr.theta for psr in psrs1])
    # LSS plotting
    hp.visufunc.projscatter(psrthts, psrphis,
                    marker='*',color='white',
                    edgecolors='k',s=100)
    if highlight is not None:
        psrnames = [p.name for p in psrs1] # LSS highlight pulsars based on name
        highlight_idx = []
        for n in highlight:
            highlight_idx.append(psrnames.index(n))
        hp.visufunc.projscatter(np.array(psrthts)[highlight_idx], 
                                np.array(psrphis)[highlight_idx],
                    marker='*',color='yellow',
                    edgecolors='k',s=100)
    if returnphitheta:
        return psrphis, psrthts

def chain_skymap(phi, theta, nside, ct=False):
    '''
    makes an array of pixel values for healpy plotting from sky location posteriors

    inputs:
    phi (array/list): burned chain of phi samples from mcmc analysis
    costheta (array/list): burned chain of costheta samples from mcmc analysis
    nside (int): should be power of 2 - the resolution of output healpy map (12Nside**2)
    ct (bool): default false - if you want to pass in costheta directly, set to True.

    outputs:
    skymap - an array of pixel values to be passed to hp.mollview or other proj.
    '''
    npix = hp.nside2npix(nside)

    # convert to HEALPix indices
    if ct:
        indices = hp.ang2pix(nside, np.arccos(theta), phi)
    else: indices = hp.ang2pix(nside, theta, phi)

    idx, counts = np.unique(indices, return_counts=True)

    # fill the fullsky map
    hpx_map = np.zeros(npix, dtype=float)
    normcts = counts / np.sum(counts) # LSS normalizing
    hpx_map[idx] = normcts

    return hpx_map


## Spikepixel utils:
def plot_injchrstr(Agwb, gamma_gw, gwfreq, injlog10rho, nfreqbins, timespan, pltax,  withspike=True):
    '''
    plots the injected characteristic strain on the matplotlib axes object provided

    inputs:
    Agwb (float): amplitude of the injected background (NOT log10!)
    gamma_gw (float): spectral index of the injected background
    gwfreq (float): the frequency of the injected binary
    injlog10rho (float): the log10 rho of the injected binary
    nfreqbins (int): the number of frequency bins used to model background/spikepixel
    timespan (int): number of years in dataset
    pltax (matplotlib axes): supply to place this injchrstrain on another plot
    '''
    # LSS making bins and frequencies
    bins = np.arange(1, nfreqbins+1)
    freqs = np.array([(bin / (timespan * 3.15e7)) for bin in bins])

    # LSS calculating power law
    hc_plaw = np.zeros((nfreqbins))
    hc_plaw = (Agwb) * (((freqs) / (1/3.15e7))**((gamma_gw-3)/(-2)))
    
    cwbin = np.argmin(np.abs((gwfreq-np.array(freqs))))
    hc_plaw_spike = hc_plaw
    
    if withspike: # plot the spike ontop of the power law 
        # LSS adding char str in quadrature
        # LSS calculating spike hc^2
        hc_spike_ = np.sqrt((10**(2*injlog10rho))*(timespan*3.15e7)*(gwfreq**3)*(np.pi**2)*12)
        hc_plaw_spike[cwbin] = np.sqrt(hc_plaw[cwbin]**2 + hc_spike_**2)
    
    # LSS plotting
    pltax.plot(freqs, hc_plaw_spike, color='k', linestyle='dashed')
    
    return hc_plaw_spike
    

def chain_skymap(phi, theta, nside, ct=False):
    '''
    makes an array of pixel values for healpy plotting from sky location posteriors

    inputs:
    phi (array/list): burned chain of phi samples from mcmc analysis
    costheta (array/list): burned chain of costheta samples from mcmc analysis
    nside (int): should be power of 2 - the resolution of output healpy map (12Nside**2)
    ct (bool): default false - if you want to pass in costheta directly, set to True.

    outputs:
    skymap - an array of pixel values to be passed to hp.mollview or other proj.
    '''
    npix = hp.nside2npix(nside)

    # convert to HEALPix indices
    if ct:
        indices = hp.ang2pix(nside, np.arccos(theta), phi)
    else: indices = hp.ang2pix(nside, theta, phi)

    idx, counts = np.unique(indices, return_counts=True)

    # fill the fullsky map
    hpx_map = np.zeros(npix, dtype=float)
    normcts = counts / np.sum(counts) # LSS normalizing
    hpx_map[idx] = normcts

    return hpx_map

def plot_charstr(log10Agw_chain, log10rho_chain, freqbin_chain, nfreqbins, timespan, ndraws=1000, gamma=13/3, plot=True):
    '''
    plots characteristic strain as characterized by a common process + free spec. spike. creates band across realizations


    inputs:
    log10Agw_chain (ndarray): 
    log10rho_chain (ndarray):
    freqbin_chain (ndarray) :
    nfreqbins (int): number of bins used to 
    timespan(float): dataset timespan in years
    ndraws (int): number of random draws to make from the chains
    gamma (float or ndarray): default is 13/3 == alpha = -2/3 
    plot (bool): do you want the plot to display?
    
    outputs:
    hc_plaw_spike (ndarray): nbins x ndraws
    
    '''
    # LSS making random draws
    randdraws = np.random.randint(low=0, high=log10Agw_chain.shape[0], size=ndraws)

    # LSS handling if fixed gamma
    if type(gamma) is float:
        gamma = np.zeros_like(log10Agw_chain)
        gamma.fill(13/3)

    # LSS converting freqbin_chain
    freq_chain = bin2freq(freqbin_chain, timespan)
    freqbin_int_chain = np.int_(np.floor(np.power(10, freqbin_chain)))
    
    # LSS making bins and frequencies
    bins = np.arange(1, nfreqbins+1)
    freqs = [(bin / (timespan * 3.15e7)) for bin in bins]

    # LSS calculating powerlaw values first
    hc_plaw = np.zeros((nfreqbins, ndraws))
    for fidx, f in enumerate(freqs):
        hc_plaw[fidx, :] = (10**log10Agw_chain[randdraws]) * (((f) / (1/3.15e7))**((gamma[randdraws]-3)/(-2)))

    # LSS calculating spike hc
    hc_spike = np.sqrt((10**(2*log10rho_chain[randdraws]))*(timespan*3.15e7)*(freq_chain[randdraws]**3)*(np.pi**2)*12)

    # LSS adding char str in quadrature
    hc_plaw_spike = hc_plaw

    for i in range(ndraws):
        hc_plaw_spike[freqbin_int_chain[randdraws[i]], i] = np.sqrt(hc_plaw_spike[freqbin_int_chain[randdraws[i]], i]**2 + hc_spike[i]**2)

    # LSS plotting
    if plot:
        for i in range(ndraws): # LSS iterate over draws
            plt.plot(freqs, hc_plaw_spike[:, i], alpha=0.2, color='C0')

        plt.loglog()
        plt.show()

    return freqs, hc_plaw_spike

def l10rho(mchirp, gwfreq, dist):
    '''
    returns the log10 rho for a given injected CW

    inputs:
    mchirp (float): chirp mass in solar masses
    gwfreq (float): frequency of GW in Hz
    dist (float): dist to CW in Mpc

    outputs:
    log10rho (float): theoretical expectation of rho (log10)
    '''
    chirpmass = (apyconst.G.value*mchirp*apyconst.M_sun.value)**(5/3)
    distance = dist*1e6*apyconst.pc.value*apyconst.c.value**4
    freq = gwfreq**(1/3)
    normalization = (12/15)*(2/3)
    l10rho = 0.5*np.log10(normalization*((chirpmass/(distance * freq))**2))
    return l10rho

def spikefreqbintruth(datasetlength, ncomp, injfreq):
    '''
    get the truth value for the spike_freq_bin param in a spike pixel model. Assumes sampling over log bins

    inputs:

    datasetlength (int): length of dataset in years
    ncomp (int): number of components/bins - usually for spike pixel this is number of years in dataset to go up to 1/yr
    injfreq (float): what freq did you inject the binary with (in hz)

    outputs:
    binval (float): a value for the true value in log bin space.
    '''
    bins = range(1, ncomp+1)
    freqs = [b/(datasetlength*3.15e7) for b in bins]
    binval = np.log10(np.argmin(np.abs(np.array(freqs)-injfreq))+1)
    return binval

def bin2freq(binarray, tspan, casttoint=True):
    '''
    a function to convert from spike_freq_bin to frequency space

    inputs:
    binarray (ndarray): thinned/burned chain array of frequency bin
    tspan (float): timespan of the dataset in years

    outputs:
    freqarray (ndarray): array of samples in frequency space
    '''
    if casttoint:
        freqarray = (np.int_(np.floor(np.power(10, binarray) + 1)) / ((tspan) * 3.15e7)) # 1 year in seconds
    else:
        freqarray = (binarray + 1) / ((tspan) * 3.15e7)
    return freqarray