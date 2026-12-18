from solution import *
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import product
import numba

out = Path('figures')
out.mkdir(exist_ok=True)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.22,'font.size':10,
                     'axes.prop_cycle':plt.cycler(color=['#11669a','#d05821','#008373','#804598'])})

def save(name):
    plt.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.09)
    plt.close()

def daily():
    path = tune()
    print("updates",len(path)-1,"cost",path[-1,2],flush=True)
    print('daily',path,flush=True)
    for u,k,v in path[[0,-1]]:
        print('half step',u,k,day(u,k,.0025),flush=True)
    U = np.linspace(.73865,.73931,13)
    K = np.linspace(9,max(path[:,1])+2,14)
    with ThreadPoolExecutor(6) as pool:
        Z = np.array(list(pool.map(lambda p:day(p[1],p[0]),product(K,U)))).reshape(len(K),-1)
    assert np.isfinite(Z).all() and np.ptp(Z) > 0
    fig,ax = plt.subplots(figsize=(7,3))
    lines = ax.contour(U,K,(Z-path[-1,2])*1e6,levels=[.1,.3,.6,1,2,4,6,9,13,18,24],cmap='viridis')
    ax.clabel(lines,fontsize=8)
    ax.plot(*path[:,:2].T,'o-',ms=3,label='Спуск')
    ax.scatter(*path[0,:2],marker='s',label='Старт',color='#d05821')
    ax.scatter(*path[-1,:2],marker='*',s=90,label='Финиш',color='#008373')
    ax.set(xlabel='Целевая загрузка u₀',ylabel='k, 1/с')
    ax.legend(fontsize=8,loc='lower right')
    save('day')


def region(ax,j):
    if j<2:
        ax.fill([0,1,1,0],[0,0,3 if not j else 0,3],color='#c2dfeb',ec='#176585')
        ax.set(xlabel='x',ylabel='y',aspect='equal',xticks=[0,1],yticks=[0,1,2,3])
        return
    t = np.linspace(0,pi,80)
    if j==2:
        for i in range(3):
            for a,b in product([0,1],repeat=2):
                v = np.insert([a,b],i,0)*np.array([1,3,2])
                w = v+np.eye(3)[i]*[1,3,2]
                for angle,color in [(0,'#d05821'),(-pi/4,'#11669a')]:
                    x,y,z = np.stack([v,w]).T
                    ax.plot(x*np.cos(angle)-y*np.sin(angle),x*np.sin(angle)+y*np.cos(angle),z,color=color)
        ax.set(xlabel='x, u',ylabel='y, v',zlabel='z, w')
    elif j==3:
        for z in [0,1]:
            ax.plot(3*np.cos(t),3*np.sin(t),z,color='C0')
            ax.plot([-3,3],[0,0],z,color='C1')
        for p in t[::4].tolist()+[pi]:
            ax.plot([3*np.cos(p)]*2,[3*np.sin(p)]*2,[0,1],color='C0',alpha=.6)
        ax.set(xlabel='x',ylabel='y',zlabel='z',title='R = 3, H = 1, срез y = 0')
    else:
        p,a = np.meshgrid(t/2,2*t)
        ax.plot_wireframe(3*np.sin(p)*np.cos(a),3*np.sin(p)*np.sin(a),3*np.cos(p),rstride=5,cstride=8,lw=.6)
        ax.plot(3*np.cos(2*t),3*np.sin(2*t),0,color='C1')
        ax.set(xlabel='x',ylabel='y',zlabel='z',title='R = 3, основание z = 0')
    ax.set_box_aspect([np.ptp(f()) for f in (ax.get_xlim,ax.get_ylim,ax.get_zlim)])
    ax.tick_params(labelsize=8,pad=0)

def integrals():
    cases = [
        ((1,3),lambda x,y:x*x+x*y+y*y,12.25,None,None),
        ((1,1),lambda x,y:3*(1-x)*(x+3*(1-x)*y),2,None,None),
        ((1,3,2),lambda u,v,w:u*u+v*v+w*w,28,lambda *x:1.,6),
        ((3,pi,1),lambda r,t,z:(1+r*r+z)*r,27*pi,lambda r,t,z:r,4.5*pi),
        ((3,2*pi,pi/2),lambda r,t,p:r**4*np.cos(p)**2*np.sin(p),32.4*pi,
         lambda r,t,p:r*r*np.sin(p),18*pi)]
    for j,(lengths,f,I,J,V) in enumerate(cases):
        fig = plt.figure(figsize=(8,2.65))
        region(fig.add_subplot(121,projection='3d' if J else None),j)
        ax = fig.add_subplot(122)
        nvals = np.array([4,8,16,32,64] if not J else [8,16,32,64])
        h = (3 if j==0 else 1)/nvals
        for label,fun,exact,trap in [('Середины',f,I,False),
                                     ('Объём',J,V,False) if J else ('Трапеции',f,I,True)]:
            vals = np.array([quad(fun,lengths,n,trap) for n in nvals])
            err = abs(vals-exact)
            print(j,label,exact)
            for n,step,x,e in zip(nvals,h,vals,err):
                print(n,step,'%.9f %.4g %.4g'%(x,e,e/exact))
            if max(err)>1e-12:
                ax.loglog(h,err,'o-',label=label if not J or fun==J else 'Интеграл')
                assert np.allclose(err[:-1]/err[1:],4,rtol=.03)
            else:
                assert np.all(err<1e-12)
        ax.set(xlabel='Шаг h',ylabel='Абсолютная ошибка')
        ax.legend()
        save('int'+str(j+1))

def checks():
    flow = np.linspace(390,570)
    plt.figure(figsize=(7,2.7))
    for T in [10,1000/60,25,50]:
        plt.plot(flow,(flow+1000/T)/60,label=f'{T:.2f} мс')
    plt.scatter(480,9,color='black',label='Рабочая точка')
    plt.xlabel('λ, запросов/с')
    plt.ylabel('c, реплики')
    plt.legend(ncol=2,fontsize=8)
    save('levels')
    fig,axes = plt.subplots(1,2,figsize=(9,3),layout='constrained')
    hs = np.logspace(-12,1,261)
    for central,label in enumerate(['Правая','Центральная']):
        vals = np.array([gradient(delay,[480,9],[h,1e-5],central)[0] for h in hs])
        errors = abs(vals-1/3600)
        i = errors.argmin()
        print(label,hs[i],vals[i],errors[i],errors[i]*3600)
        axes[0].loglog(hs,errors,label=label)
    axes[0].set(xlabel='h, запросов/с',ylabel='Ошибка производной, с²/запрос')
    for degree in (1, 2, 3):
        pred = sum(.5**i for i in range(degree+1))/60
        rel = abs(pred*30-1)
        print("Taylor",degree,pred,rel)
        assert abs(rel-.5**(degree+1))<1e-14
    h = np.linspace(.6,59.94,500)
    for d in [1,2,3]:
        axes[1].semilogy(h,1000*abs(1/(60-h)-sum((h/60)**i for i in range(d+1))/60),label=f'Порядок {d}')
    axes[1].set(xlabel='h, запросов/с',ylabel='Ошибка задержки, мс')
    for ax in axes: ax.legend()
    save('errors')
    u,k = .75,32
    M = jac(u,k)
    print('dt',boundary(lambda d:max(abs(np.linalg.eigvals(np.eye(2)+d*M)))>=1,.001,.1))
    fig,axes = plt.subplots(1,2,figsize=(9,3),layout='constrained')
    for dt in [.02,.031,.032]:
        y = euler(equilibrium(u)+[.001,0],u,k,dt,80)
        print(dt,y[-1]-equilibrium(u))
        for i,ax in enumerate(axes):
            ax.plot(dt*np.arange(81),y[:,i]-equilibrium(u)[i],label=f'{dt} с')
            ax.set(xlabel='Время, с',ylabel=['q − q*, запросы','c − c*, реплики'][i])
            ax.legend()
    save('euler')
    for u in [.6,.75,.9]:
        A = 480*(1-u)**2/u
        b = boundary(lambda k:np.linalg.eigvals(jac(u,k)).imag.max()>0,0,50)
        print('threshold',u,A/4,b,abs(b-A/4),abs(b*4/A-1))
        assert abs(b-A/4)<1e-6
    X,Y = np.meshgrid(np.linspace(9.8,11.4,180),np.linspace(7.25,10.25,180))
    plt.figure(figsize=(7,3.3))
    lines = plt.contour(X,Y,cost(np.stack([X,Y],axis=-1)),levels=[23.62,23.65,23.7,23.8,24,24.3,24.6,24.9,25.2,25.5,26],cmap='viridis')
    plt.clabel(lines,fontsize=8)
    for decay in [False,True]:
        p = descent(decay)
        print('gd',len(p)-1,*p[-1],cost(p[-1]),max(abs(p[-1]-opt)),max(abs(p[-1]-opt))/max(opt))
        assert max(abs(p[-1]-opt))<1e-6
        plt.plot(*p.T,'o-',ms=3,label='Убывающий' if decay else 'Постоянный')
    plt.scatter(*opt,marker='*',s=110,color='black',label='Минимум')
    plt.xlabel('c₁, реплики')
    plt.ylabel('c₂, реплики')
    plt.legend()
    save('descent')

if __name__ == "__main__":
    integrals()
    checks()
    daily()
