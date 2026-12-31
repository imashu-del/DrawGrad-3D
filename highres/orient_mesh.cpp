#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
struct Point {float x,y,z;};
struct Tri {uint32_t a,b,c;};
struct Edge {uint64_t key; uint32_t face_dir;};
struct ParityDSU {
    std::vector<uint32_t> parent;
    std::vector<uint8_t> rank, parity;
    explicit ParityDSU(size_t n):parent(n),rank(n,0),parity(n,0){std::iota(parent.begin(),parent.end(),0);}
    uint32_t find(uint32_t x){if(parent[x]==x)return x;uint32_t p=parent[x],r=find(p);parity[x]^=parity[p];parent[x]=r;return r;}
    bool join(uint32_t a,uint32_t b,uint8_t required){uint32_t ra=find(a),rb=find(b);uint8_t rel=parity[a]^parity[b]^required;if(ra==rb)return rel==0;if(rank[ra]>rank[rb])std::swap(ra,rb);parent[ra]=rb;parity[ra]=rel;if(rank[ra]==rank[rb])rank[rb]++;return true;}
};
static Point minus(Point a,Point b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static Point cross(Point a,Point b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static double dot(Point a,Point b){return double(a.x)*b.x+double(a.y)*b.y+double(a.z)*b.z;}
static void add(Point& a,Point b){a.x+=b.x;a.y+=b.y;a.z+=b.z;}
int main(int argc,char**argv){
    if(argc!=3){std::cerr<<"Usage: orient_mesh input.bin output.bin\n";return 1;}
    std::ifstream in(argv[1],std::ios::binary);uint32_t nv,nf;in.read((char*)&nv,4);in.read((char*)&nf,4);
    if(!in||!nv||!nf||nf>=0x80000000u){return 2;}
    std::vector<Point> verts(nv);std::vector<Tri> faces(nf);
    in.read((char*)verts.data(),size_t(nv)*sizeof(Point));in.read((char*)faces.data(),size_t(nf)*sizeof(Tri));if(!in)return 3;in.close();
    std::vector<Edge> edges;edges.reserve(size_t(nf)*3);
    auto addEdge=[&](uint32_t a,uint32_t b,uint32_t i){uint32_t lo=std::min(a,b),hi=std::max(a,b);edges.push_back({uint64_t(lo)*nv+hi,(i<<1)|(uint32_t)(a<b)});};
    for(uint32_t i=0;i<nf;i++){Tri t=faces[i];if(t.a>=nv||t.b>=nv||t.c>=nv)return 4;addEdge(t.a,t.b,i);addEdge(t.b,t.c,i);addEdge(t.c,t.a,i);}
    std::cout<<"Sorting "<<edges.size()<<" directed edges"<<std::endl;
    std::sort(edges.begin(),edges.end(),[](const Edge& a,const Edge& b){return a.key<b.key;});
    ParityDSU d(nf);uint64_t before=0,after=0,boundary=0,nonmanifold=0;
    for(size_t lo=0,hi=0;lo<edges.size();lo=hi){hi=lo+1;while(hi<edges.size()&&edges[hi].key==edges[lo].key)hi++;if(hi-lo==1){boundary++;continue;}if(hi-lo!=2){nonmanifold++;continue;}uint32_t a=edges[lo].face_dir,b=edges[lo+1].face_dir;uint8_t req=(a&1)==(b&1);before+=req;if(!d.join(a>>1,b>>1,req))after++;}
    std::vector<Edge>().swap(edges);
    Point center{0,0,0};double sx=0,sy=0,sz=0;for(Point v:verts){sx+=v.x;sy+=v.y;sz+=v.z;}
    center={float(sx/nv),float(sy/nv),float(sz/nv)};
    std::vector<double> volumes(nf,0.0);
    for(uint32_t i=0;i<nf;i++){uint32_t r=d.find(i);Tri t=faces[i];Point a=verts[t.a],b=verts[t.b],c=verts[t.c];double volume=dot(minus(a,center),cross(minus(b,a),minus(c,a)));volumes[r]+=(d.parity[i]?-volume:volume);}
    std::vector<Point> normals(nv,{0,0,0});uint64_t flipped=0;
    for(uint32_t i=0;i<nf;i++){uint32_t r=d.find(i);Tri& t=faces[i];if(bool(d.parity[i])!=(volumes[r]<0)){std::swap(t.b,t.c);flipped++;}Point a=verts[t.a],b=verts[t.b],c=verts[t.c];Point n=cross(minus(b,a),minus(c,a));add(normals[t.a],n);add(normals[t.b],n);add(normals[t.c],n);}
    for(Point& n:normals){float len=std::sqrt(n.x*n.x+n.y*n.y+n.z*n.z);if(len>1e-12f){n.x/=len;n.y/=len;n.z/=len;}else n={0,1,0};}
    std::ofstream out(argv[2],std::ios::binary);out.write((char*)faces.data(),size_t(nf)*sizeof(Tri));out.write((char*)normals.data(),size_t(nv)*sizeof(Point));
    std::cout<<"Winding conflicts "<<before<<" -> "<<after<<"; boundary "<<boundary<<"; nonmanifold "<<nonmanifold<<"; flipped "<<flipped<<std::endl;
    return out?0:5;
}
