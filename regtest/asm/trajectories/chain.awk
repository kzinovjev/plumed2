BEGIN {
  pi=3.14159265358979
  for(f=0; f<nframes; f++) {
    x=i/(nnodes-1)
    p=2*pi/3+x*2*pi/3+1.4/(nnodes-1)*(sin(0.9*f+i)+sin(0.37*f+2*i))/1.4142
    r=1.2+0.3*sin(pi*x)+0.05*(sin(1.3*f+3*i)+cos(0.51*f+i))
    if(f>=first) printf "4\n10 10 10\nX 1 0 0\nX 0 0 0\nX 0 0 1\nX %.8f %.8f 1\n",r*cos(p),r*sin(p)
  }
}
