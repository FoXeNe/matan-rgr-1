import numpy as np
from numba import njit
from math import sin, pi

R = np.array([8., 16/3])
opt = R + np.sqrt(R)
u_start = 8/opt[0]
k_start = 120*(1-u_start)**2/u_start

@njit(nogil=True)
def day(u0, k, dt=0.005):
    """Mean cost over one day. Ring buffer holds past utilization."""
    m = round(.01/dt)
    assert m >= 1 and abs(m*dt-.01)<1e-12
    past = np.full(m, u_start)
    q, c = np.sqrt(8.), 8+np.sqrt(8.)
    total = correction = 0.
    count = round(86400/dt)
    for i in range(count):
        t = i*dt
        flow = 480*(1+.2*sin(2*pi*t/86400)+.5*(43200<=t<43800))
        u = q/(1+q)
        old = past[i % m]
        past[i % m] = u
        # Compensated sum for small differences between runs
        add = (q+c)-correction
        tmp = total+add
        correction = (tmp-total)-add
        total = tmp
        q += dt*(flow-60*c*u)
        c += dt*k*c*(old/u0-1)
        if not (q>=0 and c>0):
            return np.inf
    return total/count

def gradient(f, x, h, central=True):
    x = np.asarray(x, dtype=float)
    steps = np.broadcast_to(h, x.shape)
    return np.array([(f(x+d)-f(x-d))/(2*s) if central else
                     (f(x+d)-f(x))/s for d,s in zip(np.diag(steps), steps)])

def quad(f, lengths, n, trap=False):
    """Tensor product rule with n intervals per axis."""
    h = np.array(lengths)/n
    nodes = np.arange(n+1) if trap else np.arange(n)+.5
    x = np.meshgrid(*(nodes*d for d in h), indexing='ij', sparse=True)
    values = np.broadcast_to(f(*x), (len(nodes),)*len(h)).copy()
    if trap:
        for i in range(len(h)):
            np.moveaxis(values,i,0)[[0,-1]] *= .5
    return values.sum()*h.prod()

def delay(x):
    return 1/(60*x[1]-x[0])

def equilibrium(u):
    return np.array([u/(1-u),8/u])

def field(x,u0,k):
    q,c = x
    u = q/(1+q)
    return np.array([480-60*c*u,k*c*(u/u0-1)])

def euler(x,u,k,dt,n):
    y = np.empty((n+1,2))
    y[0] = x
    for i in range(n):
        y[i+1] = y[i]+dt*field(y[i],u,k)
    return y

def jac(u,k):
    return np.array([gradient(lambda x:field(x,u,k)[i],equilibrium(u),1e-5)
                     for i in range(2)])

def boundary(predicate,left,right):
    assert not predicate(left) and predicate(right)
    while right-left>1e-9:
        mid = (right+left)/2
        if predicate(mid):
            right = mid
        else:
            left = mid
    return (left+right)/2

def cost(x):
    return (x+R/(x-R)).sum(axis=-1)

def descent(decay):
    x = np.array([10.,10.])
    path = [x]
    for i in range(10000):
        g = 1-R/(x-R)**2
        if max(abs(g))<1e-8:
            return np.array(path)
        eta = 1.1/(1+.03*i) if decay else .5
        x = x-eta*g
        assert np.all(x>R) and cost(x)<=cost(path[-1])+1e-12
        path.append(x)
    raise RuntimeError("Iteration limit")

def tune():
    x = np.array([u_start,k_start])
    f = lambda z: day(*z)
    path = [[*x,f(x)]]
    for _ in range(60):
        g = gradient(f,x,[1e-5,.05])
        d = np.array([.006,2e7])*g
        factor = 1.
        while factor>1e-8:
            y = x-factor*d
            if 0<y[0]<1 and y[1]>0 and f(y)<path[-1][2]:
                break
            factor /= 2
        if factor<=1e-8:
            break
        x = y
        path.append([*x,f(x)])
        if path[-2][2]-path[-1][2]<1e-10:
            break
    return np.array(path)
