"""SYNTHETIC ERA5-like arrays for tests only (not real data)."""
import numpy as np
def synth(nt=60, ny=24, nx=24, seed=0):
    """SYNTHETIC ERA5-like arrays with known physics: log-law surface layer, stability-dependent shear,
    a nocturnal low-level jet (negative shear above ~300 m at night), Ekman-like veer."""
    rng=np.random.default_rng(seed)
    plev=np.array([1000,975,950,925,900,875,850,825,800.])
    lat=np.linspace(30,8,ny); lon=np.linspace(70,90,nx)
    t0=np.datetime64('2024-01-01T00:00')
    time=np.array([t0+np.timedelta64(3*i,'h') for i in range(nt)])
    zs=np.clip(rng.normal(300,300,(ny,nx)),0,1500)*9.80665
    hours=(np.arange(nt)*3)%24
    day=np.isin(hours,[3,6,9,12])          # UTC ~ IST daytime
    A={'time':time,'lat':lat,'lon':lon,'plev_hpa':plev}
    shp=(nt,9,ny,nx)
    # heights of pressure levels: hypsometric with H=8.4km; p_sfc from elevation
    elev=zs/9.80665
    psfc=101325*np.exp(-elev/8400)
    sp=np.broadcast_to(psfc,(nt,ny,nx)).astype('f4')*(1+rng.normal(0,0.002,(nt,ny,nx)))
    hmsl=8400*np.log(101325/(plev[:,None,None]*100))   # level MSL height
    z=np.broadcast_to(hmsl*9.80665,shp).astype('f4')
    hagl=hmsl[None]-elev[None,None]
    G=rng.uniform(5,14,(nt,1,ny,nx))      # upper wind
    dirn=np.radians(rng.uniform(0,360,(nt,1,ny,nx)))
    stab=np.where(day[:,None,None,None],-1.0,1.0)
    alpha=np.where(stab<0,0.08,0.3)
    hh=np.clip(hagl,1,None)
    spd=G*np.clip((hh/1000.0),0.01,None)**alpha
    jet=np.where(stab>0, 1+0.5*np.exp(-((hh-250)/120)**2),1.0)   # LLJ peak at 250 m at night
    spd=spd*jet
    veer=np.radians(np.where(stab>0,25,8))*np.clip(1-hh/1000,0,1)
    ang=dirn+veer
    u=(spd*np.cos(ang)).astype('f4'); v=(spd*np.sin(ang)).astype('f4')
    def at(h):
        s=G[:,0]*(h/1000.0)**alpha[:,0]; s=s*np.where(stab[:,0]>0,1+0.5*np.exp(-((h-250)/120)**2),1)
        a=dirn[:,0]+np.radians(np.where(stab[:,0]>0,25,8))*(1-h/1000)
        return (s*np.cos(a)).astype('f4'),(s*np.sin(a)).astype('f4')
    A['u100'],A['v100']=at(100.0); A['u10'],A['v10']=at(10.0)
    A['z']=z; A['u']=u; A['v']=v
    T=288-0.0065*hmsl
    A['t']=np.broadcast_to(T,shp).astype('f4')+np.where(stab>0,0.004*hagl.clip(0,400)[None],-0.003*hagl.clip(0,400)[None]).astype('f4').reshape(shp)
    A['t2m']=(288-0.0065*elev)[None]+np.zeros((nt,ny,nx),'f4')
    A['sp']=sp; A['zs']=np.broadcast_to(zs,(nt,ny,nx)).astype('f4')
    A['blh']=np.where(day[:,None,None],1500.0,250.0)+np.zeros((nt,ny,nx),'f4')
    A['fsr']=np.full((nt,ny,nx),0.1,'f4')
    return A
