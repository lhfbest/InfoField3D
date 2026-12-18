// Closed-form optical depth and its camera gradient. One independent ray per source.
#include <cmath>
#include <algorithm>
extern "C" void rays(int n, int units, int threads, const double* Q, const double* qr,
    const double* c, const double* amp, const unsigned char* keep,
    const double* dirs, const double* lengths, double* out) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(n*units >= 12000)
    for(int i=0;i<n;i++){
        const double* d=dirs+3*i;
        const double L=lengths[i];
        double tau=0, end=0, g[3]={};
        for(int j=0;j<units;j++){
            int k=i*units+j;
            if(!keep[k]) continue;
            const double *q=Q+9*j,*r=qr+3*k;
            double a=0,b=0,t[3];
            for(int m=0;m<3;m++){
                t[m]=q[3*m]*d[0]+q[3*m+1]*d[1]+q[3*m+2]*d[2];
                a+=d[m]*t[m]; b+=d[m]*r[m];
            }
            const double perp=c[k]-b*b/a;
            // All three exponential factors round to zero in binary64.
            if(perp>1492) continue;
            double root=std::sqrt(2*a), lo=b/root, hi=(a*L+b)/root;
            double diff=lo>=0 ? std::erfc(lo)-std::erfc(hi) :
                (hi<=0 ? std::erfc(-hi)-std::erfc(-lo) : std::erf(hi)-std::erf(lo));
            double e=-.5*std::max(perp,0.), ratio=perp>=0?b/a:0;
            double I=amp[j]*std::exp(e)*std::sqrt(3.141592653589793/(2*a))*diff;
            double p0=amp[j]*std::exp(e-lo*lo), p1=amp[j]*std::exp(e-hi*hi);
            double db=ratio*I+(p1-p0)/a;
            double da=((a*L-b)*p1+b*p0)/(2*a*a)-.5*I*(1/a+ratio*ratio);
            for(int m=0;m<3;m++)
                g[m]+=da*(t[m]+q[m]*d[0]+q[m+3]*d[1]+q[m+6]*d[2])+db*r[m];
            tau+=I; end+=p1;
        }
        out[5*i]=tau;out[5*i+1]=end;
        for(int m=0;m<3;m++)out[5*i+2+m]=g[m];
    }
}
