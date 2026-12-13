// r3d.c - small 3D cartoon renderer (signed-distance ray marching), CPU only.
// Reads scenes as float32 records on stdin, writes raw RGB24 frames on stdout.
//   record header: kind, nprims, cam(px,py,pz, tx,ty,tz, fovdeg)
//   kind 0 = static world for a new shot (rendered once, cached)
//   kind 1 = one animation frame (characters), composited over the cached world
//   prim: type, group, k, mat, r,g,b, p[16], e[10]   (33 floats)
// build: gcc -O3 -march=native -ffast-math -fopenmp r3d.c -o r3d -lm
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef struct { float x, y, z; } V;
static inline V v3(float x, float y, float z) { V a = {x, y, z}; return a; }
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V sub(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V mulv(V a, V b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len(V a) { return sqrtf(dot(a, a)); }
static inline V norm(V a) { float l = len(a); return l > 1e-9f ? mul(a, 1.0f / l) : a; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline V mix(V a, V b, float t) { return add(mul(a, 1 - t), mul(b, t)); }
static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline float sstep(float a, float b, float x) { float t = clampf((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
static inline float sgn(float x) { return x < 0 ? -1.0f : 1.0f; }

#define NF 33
#define MAXP 4096
#define MAXG 512
typedef struct { int type, group, mat; float k; V col; float p[16]; float e[10]; } Prim;
typedef struct { int start, n; float k; V c; float R; } Group;
typedef struct { Prim pr[MAXP]; int np; Group g[MAXG]; int ng; } Scene;

static Scene ST, DY;
static int W, H;
static V cam_o, cam_f, cam_r, cam_u; static float cam_h;
static const float FAR = 80.0f;
static V LDIR;

// ---------------------------------------------------------------- distance functions
static inline float sd_prim(const Prim *q, V p) {
    if (q->type == 0) return len(sub(p, v3(q->p[0], q->p[1], q->p[2]))) - q->p[3];
    if (q->type == 1) {
        V a = v3(q->p[0], q->p[1], q->p[2]), b = v3(q->p[3], q->p[4], q->p[5]);
        float r1 = q->p[6], r2 = q->p[7];
        V ba = sub(b, a); float l2 = dot(ba, ba), rr = r1 - r2, a2 = l2 - rr * rr, il2 = 1.0f / l2;
        V pa = sub(p, a); float y = dot(pa, ba), z = y - l2;
        V t = sub(mul(pa, l2), mul(ba, y)); float x2 = dot(t, t), y2 = y * y * l2, z2 = z * z * l2;
        float k = sgn(rr) * rr * rr * x2;
        if (sgn(z) * a2 * z2 > k) return sqrtf(x2 + z2) * il2 - r2;
        if (sgn(y) * a2 * y2 < k) return sqrtf(x2 + y2) * il2 - r1;
        return (sqrtf(x2 * a2 * il2) + y * rr) * il2 - r1;
    }
    V d = sub(p, v3(q->p[0], q->p[1], q->p[2]));
    V l = v3(d.x * q->p[6] + d.y * q->p[7] + d.z * q->p[8],
             d.x * q->p[9] + d.y * q->p[10] + d.z * q->p[11],
             d.x * q->p[12] + d.y * q->p[13] + d.z * q->p[14]);
    V r = v3(q->p[3], q->p[4], q->p[5]);
    float k0 = len(v3(l.x / r.x, l.y / r.y, l.z / r.z));
    float k1 = len(v3(l.x / (r.x * r.x), l.y / (r.y * r.y), l.z / (r.z * r.z)));
    if (k1 < 1e-9f) return -fminf(r.x, fminf(r.y, r.z));
    return k0 * (k0 - 1.0f) / k1;
}

static V prim_center(const Prim *q) {
    if (q->type == 1) return mul(add(v3(q->p[0], q->p[1], q->p[2]), v3(q->p[3], q->p[4], q->p[5])), 0.5f);
    return v3(q->p[0], q->p[1], q->p[2]);
}
static float prim_extent(const Prim *q) {
    if (q->type == 0) return q->p[3];
    if (q->type == 1) return 0.5f * len(sub(v3(q->p[0], q->p[1], q->p[2]), v3(q->p[3], q->p[4], q->p[5]))) + fmaxf(q->p[6], q->p[7]);
    return fmaxf(q->p[3], fmaxf(q->p[4], q->p[5]));
}

static void build_groups(Scene *s) {
    s->ng = 0;
    for (int i = 0; i < s->np;) {
        int j = i; V c = v3(0, 0, 0);
        while (j < s->np && s->pr[j].group == s->pr[i].group) { c = add(c, prim_center(&s->pr[j])); j++; }
        Group *g = &s->g[s->ng++];
        g->start = i; g->n = j - i; g->k = s->pr[i].k; g->c = mul(c, 1.0f / (j - i)); g->R = 0;
        for (int q = i; q < j; q++) {
            float e = len(sub(prim_center(&s->pr[q]), g->c)) + prim_extent(&s->pr[q]);
            if (e > g->R) g->R = e;
        }
        g->R += g->k + 0.01f;
        i = j;
        if (s->ng >= MAXG) break;
    }
}

static inline float group_d(const Scene *s, const Group *g, V p, V *col, int *pi) {
    const Prim *q = &s->pr[g->start];
    float d = sd_prim(q, p), md = d; V c = q->col; int mp = g->start;
    for (int i = 1; i < g->n; i++) {
        q = &s->pr[g->start + i];
        float d2 = sd_prim(q, p);
        if (d2 < md) { md = d2; mp = g->start + i; }
        if (g->k > 0) {
            float h = clampf(0.5f + 0.5f * (d2 - d) / g->k, 0, 1);
            d = d2 * (1 - h) + d * h - g->k * h * (1 - h);
            if (col) c = mix(q->col, c, h);
        } else if (d2 < d) { d = d2; c = q->col; }
    }
    if (col) *col = c;
    if (pi) *pi = mp;
    return d;
}

static inline float map(const Scene *s, V p, V *col, int *pi, int *gi) {
    float best = 1e9f;
    for (int i = 0; i < s->ng; i++) {
        const Group *g = &s->g[i];
        float lb = len(sub(p, g->c)) - g->R;
        if (lb > best) continue;
        V c; int q;
        float d = group_d(s, g, p, col ? &c : NULL, &q);
        if (d < best) { best = d; if (col) *col = c; if (pi) *pi = q; if (gi) *gi = i; }
    }
    return best;
}

// ray interval covered by the groups' bounding spheres
static inline int bounds(const Scene *s, V ro, V rd, float *t0, float *t1) {
    float a = 1e9f, b = -1e9f;
    for (int i = 0; i < s->ng; i++) {
        V oc = sub(ro, s->g[i].c);
        float bq = dot(oc, rd), cq = dot(oc, oc) - s->g[i].R * s->g[i].R, h = bq * bq - cq;
        if (h < 0) continue;
        h = sqrtf(h);
        float e0 = -bq - h, e1 = -bq + h;
        if (e1 < 0) continue;
        if (e0 < a) a = e0;
        if (e1 > b) b = e1;
    }
    if (b < 0) return 0;
    *t0 = a < 0.01f ? 0.01f : a; *t1 = b;
    return 1;
}

static float march(const Scene *s, V ro, V rd, float tmax) {
    float t0, t1;
    if (!bounds(s, ro, rd, &t0, &t1)) return -1;
    if (t1 > tmax) t1 = tmax;
    float t = t0;
    for (int i = 0; i < 96 && t < t1; i++) {
        float d = map(s, add(ro, mul(rd, t)), NULL, NULL, NULL);
        if (d < 0.0012f * (1 + t * 0.3f)) return t;
        t += d * 0.92f;
    }
    return -1;
}

static float shadow(const Scene *s, V ro, V rd) {
    float t0, t1;
    if (!bounds(s, ro, rd, &t0, &t1)) return 1;
    float res = 1, t = 0.03f;
    if (t1 > 12) t1 = 12;
    for (int i = 0; i < 28 && t < t1; i++) {
        float d = map(s, add(ro, mul(rd, t)), NULL, NULL, NULL);
        if (d < 0.002f) return 0;
        float r = 7.0f * d / t;
        if (r < res) res = r;
        t += clampf(d, 0.03f, 0.3f);
    }
    return clampf(res, 0, 1);
}

static V normal(const Scene *s, V p) {
    const float e = 0.0015f;
    V k0 = v3(1, -1, -1), k1 = v3(-1, -1, 1), k2 = v3(-1, 1, -1), k3 = v3(1, 1, 1);
    V n = add(add(mul(k0, map(s, add(p, mul(k0, e)), NULL, NULL, NULL)), mul(k1, map(s, add(p, mul(k1, e)), NULL, NULL, NULL))),
              add(mul(k2, map(s, add(p, mul(k2, e)), NULL, NULL, NULL)), mul(k3, map(s, add(p, mul(k3, e)), NULL, NULL, NULL))));
    return norm(n);
}

// ---------------------------------------------------------------- noise / sky / ground
static inline float hash2(float x, float y) { float h = sinf(x * 127.1f + y * 311.7f) * 43758.5453f; return h - floorf(h); }
static float vnoise(float x, float y) {
    float ix = floorf(x), iy = floorf(y), fx = x - ix, fy = y - iy;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    float a = hash2(ix, iy), b = hash2(ix + 1, iy), c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}
static float fbm(float x, float y) {
    float s = 0, a = 0.5f;
    for (int i = 0; i < 4; i++) { s += a * vnoise(x, y); x = x * 2.03f + 7.1f; y = y * 2.03f + 3.7f; a *= 0.5f; }
    return s;
}
static V lin(V c) { return v3(powf(c.x, 2.2f), powf(c.y, 2.2f), powf(c.z, 2.2f)); }
static const V SKYZ = {0.10f, 0.30f, 0.80f}, SKYH = {0.52f, 0.74f, 0.95f};
static V sky(V rd) {
    float y = rd.y < 0 ? 0 : rd.y;
    V c = mix(SKYH, SKYZ, powf(y, 0.55f));
    float px = rd.x / (rd.y + 0.18f) * 1.1f, pz = rd.z / (rd.y + 0.18f) * 1.1f;
    float n = fbm(px + 3.0f, pz * 1.6f + 1.0f);
    float cl = sstep(0.50f, 0.68f, n) * sstep(0.03f, 0.22f, rd.y);
    c = mix(c, v3(1.0f, 1.0f, 1.0f), cl * 0.92f);
    float sun = powf(clampf(dot(rd, LDIR), 0, 1), 60.0f);
    return add(c, mul(v3(1.0f, 0.9f, 0.6f), sun * 0.25f));
}

// ---------------------------------------------------------------- materials + lighting
static V surface(const Scene *s, V p, V n, V rd, V alb, int pi, const Scene *shs, float *spec_out) {
    const Prim *q = &s->pr[pi];
    float spec = 0.10f, gloss = 24;
    V emis = v3(0, 0, 0);
    alb = lin(alb);
    if (q->mat == 1) {                       // face: painted mouth, cheeks, brows
        V c = v3(q->p[0], q->p[1], q->p[2]);
        V nn = norm(sub(p, c));
        V fw = v3(q->e[0], q->e[1], q->e[2]), up = v3(q->e[3], q->e[4], q->e[5]), rt = cross(up, fw);
        float u = dot(nn, rt), vv = dot(nn, up), w = dot(nn, fw);
        float open = q->e[6], smile = q->e[7], brow = q->e[8], mw = q->e[9];
        if (w > 0.15f) {
            float du = fabsf(u) - 0.56f, dv = vv + 0.20f;
            float bl = expf(-(du * du + dv * dv) / 0.013f) * 0.50f;
            alb = mix(alb, lin(v3(1.0f, 0.42f, 0.45f)), bl);
            if (mw > 0) {
                float au = fabsf(u);
                if (au < mw) {
                    float tp = 1 - (u / mw) * (u / mw);
                    float vc = -0.43f + smile * 0.95f * u * u;
                    float bot = vc - open * 0.30f * tp;
                    if (open > 0.06f && vv < vc + 0.012f && vv > bot - 0.012f) {
                        alb = lin(v3(0.42f, 0.06f, 0.10f));
                        if (vv < bot + (vc - bot) * 0.42f) alb = lin(v3(0.95f, 0.45f, 0.50f));
                        if (open > 0.3f && vv > vc - 0.045f * tp && au < mw * 0.72f) alb = v3(0.95f, 0.95f, 0.95f);
                        spec = 0.3f;
                    } else if (fabsf(vv - vc) < 0.020f * sqrtf(tp) + 0.003f) alb = lin(v3(0.40f, 0.10f, 0.10f));
                }
                float bu = fabsf(u) - 0.40f, bv = vv - (0.43f + 0.07f * brow) + 0.9f * bu * bu;
                if (fabsf(bu) < 0.13f && fabsf(bv) < 0.024f) alb = lin(v3(0.12f, 0.08f, 0.07f));
            }
        }
    } else if (q->mat == 2) {                // eye
        V c = v3(q->p[0], q->p[1], q->p[2]);
        V nn = norm(sub(p, c));
        V g = v3(q->e[0], q->e[1], q->e[2]), up = v3(q->e[7], q->e[8], q->e[9]);
        float d = dot(nn, g);
        if (q->e[3] > 0.5f) {                // closed lid
            if (fabsf(dot(nn, up) + 0.05f) < 0.10f && d > 0.25f) alb = lin(v3(0.15f, 0.08f, 0.06f));
        } else {
            alb = v3(0.96f, 0.96f, 0.97f);
            if (d > 0.74f) alb = lin(v3(q->e[4], q->e[5], q->e[6]));
            if (d > 0.74f && d < 0.78f) alb = mul(alb, 0.5f);
            if (d > 0.90f) alb = v3(0.01f, 0.01f, 0.012f);
            V hd = norm(add(g, add(mul(up, 0.42f), mul(cross(up, g), 0.30f))));
            if (dot(nn, hd) > 0.988f) emis = v3(1.2f, 1.2f, 1.2f);
            V hd2 = norm(add(g, add(mul(up, -0.30f), mul(cross(up, g), -0.26f))));
            if (dot(nn, hd2) > 0.996f) emis = v3(0.8f, 0.8f, 0.8f);
            spec = 0.6f; gloss = 80;
        }
    } else if (q->mat == 3) { spec = 0.45f; gloss = 50; }      // glossy
    else if (q->mat == 4) { spec = 0.03f; }                     // matte (foliage, cloth)

    float nl = dot(n, LDIR);
    float wrap = clampf((nl + 0.30f) / 1.30f, 0, 1);
    float sh = nl > -0.25f ? shadow(shs, add(p, mul(n, 0.012f)), LDIR) : 0;
    sh = 0.25f + 0.75f * sh;
    float ao = 1;
    for (int i = 1; i <= 3; i++) {
        float h = 0.05f * i;
        float d = map(s, add(p, mul(n, h)), NULL, NULL, NULL);
        ao -= (h - d) * (0.9f / i);
    }
    ao = clampf(ao, 0.25f, 1);
    V skyc = mix(v3(0.34f, 0.40f, 0.22f), v3(0.55f, 0.68f, 0.95f), 0.5f + 0.5f * n.y);
    V sun = v3(1.30f, 1.20f, 1.02f);
    V c = mulv(alb, add(mul(sun, wrap * sh), mul(skyc, 0.62f * ao)));
    float fr = powf(1 - clampf(dot(n, mul(rd, -1)), 0, 1), 3.0f);
    c = add(c, mul(v3(0.75f, 0.85f, 1.0f), fr * 0.22f * (0.6f + 0.4f * n.y)));
    V hv = norm(sub(LDIR, rd));
    c = add(c, mul(sun, spec * powf(clampf(dot(n, hv), 0, 1), gloss) * sh));
    return add(c, emis);
}

static inline V ray_dir(float px, float py) {
    float u = (2 * px / W - 1) * cam_h * W / H, vv = (1 - 2 * py / H) * cam_h;
    return norm(add(cam_f, add(mul(cam_r, u), mul(cam_u, vv))));
}
static inline V tone(V c) {
    c = v3(c.x / (1 + 0.18f * c.x), c.y / (1 + 0.18f * c.y), c.z / (1 + 0.18f * c.z));
    float l = 0.3f * c.x + 0.59f * c.y + 0.11f * c.z;
    c = mix(v3(l, l, l), c, 1.18f);
    return v3(powf(clampf(c.x, 0, 1), 0.4545f), powf(clampf(c.y, 0, 1), 0.4545f), powf(clampf(c.z, 0, 1), 0.4545f));
}

// static world sample: returns linear colour, depth, ground flag
static V trace_static(float px, float py, float *depth, int *ground) {
    V rd = ray_dir(px, py), ro = cam_o;
    float tg = rd.y < -1e-4f ? -ro.y / rd.y : -1;
    float t = march(&ST, ro, rd, tg > 0 ? tg : FAR);
    *ground = 0;
    V c;
    if (t > 0) {
        V p = add(ro, mul(rd, t)); V alb; int pi;
        map(&ST, p, &alb, &pi, NULL);
        c = surface(&ST, p, normal(&ST, p), rd, alb, pi, &ST, NULL);
        *depth = t;
    } else if (tg > 0 && tg < FAR) {
        V p = add(ro, mul(rd, tg));
        float n1 = fbm(p.x * 0.9f, p.z * 0.9f), n2 = vnoise(p.x * 14.0f, p.z * 14.0f);
        V alb = mix(lin(v3(0.30f, 0.62f, 0.16f)), lin(v3(0.50f, 0.78f, 0.22f)), sstep(0.3f, 0.7f, n1));
        alb = mul(alb, 0.88f + 0.24f * n2);
        float sh = 0.30f + 0.70f * shadow(&ST, add(p, v3(0, 0.01f, 0)), LDIR);
        float occ = clampf(map(&ST, add(p, v3(0, 0.02f, 0)), NULL, NULL, NULL) / 0.30f, 0, 1);
        c = mulv(alb, add(mul(v3(1.30f, 1.20f, 1.02f), LDIR.y * sh), mul(v3(0.55f, 0.68f, 0.95f), 0.55f * (0.55f + 0.45f * occ))));
        *depth = tg; *ground = 1; t = tg;
    } else { *depth = FAR; return sky(rd); }
    float fog = 1 - expf(-t * 0.013f);
    return mix(c, SKYH, fog * 0.85f);
}

static V *bg_col; static float *bg_depth; static unsigned char *bg_ground;
#define NCACHE 8
static struct { float key[8]; V *col; float *depth; unsigned char *ground; int used; } CACHE[NCACHE];

static void render_static(void) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            V acc = v3(0, 0, 0); float d = 0; int g = 0, gg; float dd;
            static const float ox[4] = {0.375f, 0.875f, 0.125f, 0.625f}, oy[4] = {0.125f, 0.375f, 0.625f, 0.875f};
            for (int s = 0; s < 4; s++) acc = add(acc, tone(trace_static(x + ox[s], y + oy[s], &dd, &gg)));
            trace_static(x + 0.5f, y + 0.5f, &d, &g);
            bg_col[y * W + x] = mul(acc, 0.25f); bg_depth[y * W + x] = d; bg_ground[y * W + x] = (unsigned char)g;
        }
}

// one sample of a frame: characters over the cached world
static V trace_dyn(float px, float py, int ix, int iy, int *id) {
    V rd = ray_dir(px, py), ro = cam_o;
    int i = iy * W + ix;
    float bd = bg_depth[i];
    float t = march(&DY, ro, rd, bd);
    if (t > 0) {
        V p = add(ro, mul(rd, t)); V alb; int pi, gi;
        map(&DY, p, &alb, &pi, &gi);
        *id = gi + 1;
        return tone(surface(&DY, p, normal(&DY, p), rd, alb, pi, &DY, NULL));
    }
    *id = 0;
    V c = bg_col[i];
    if (bg_ground[i]) {
        V p = add(ro, mul(rd, bd));
        float sh = shadow(&DY, add(p, v3(0, 0.01f, 0)), LDIR);
        float d = map(&DY, add(p, v3(0, 0.02f, 0)), NULL, NULL, NULL);
        float occ = clampf(d / 0.22f, 0, 1);
        float f = (0.58f + 0.42f * sh) * (0.72f + 0.28f * occ);
        c = mulv(c, v3(f, f, f * 0.96f + 0.04f));
    }
    return c;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: r3d W H\n"); return 1; }
    W = atoi(argv[1]); H = atoi(argv[2]);
    LDIR = norm(v3(0.50f, 0.80f, 0.45f));
    V *col = malloc(sizeof(V) * W * H); int *ids = malloc(sizeof(int) * W * H);
    unsigned char *out = malloc(W * H * 3);
    float hdr[9]; static float buf[MAXP * NF];
    while (fread(hdr, sizeof(float), 9, stdin) == 9) {
        int kind = (int)hdr[0], n = (int)hdr[1];
        if (n > MAXP) n = MAXP;
        if (n && fread(buf, sizeof(float), (size_t)n * NF, stdin) != (size_t)n * NF) break;
        Scene *s = kind == 0 ? &ST : &DY;
        s->np = n;
        for (int i = 0; i < n; i++) {
            float *f = buf + i * NF; Prim *q = &s->pr[i];
            q->type = (int)f[0]; q->group = (int)f[1]; q->k = f[2]; q->mat = (int)f[3];
            q->col = v3(f[4], f[5], f[6]);
            memcpy(q->p, f + 7, 16 * sizeof(float)); memcpy(q->e, f + 23, 10 * sizeof(float));
        }
        build_groups(s);
        if (kind == 0) {
            cam_o = v3(hdr[2], hdr[3], hdr[4]);
            cam_f = norm(sub(v3(hdr[5], hdr[6], hdr[7]), cam_o));
            cam_r = norm(cross(cam_f, v3(0, 1, 0))); cam_u = cross(cam_r, cam_f);
            cam_h = tanf(hdr[8] * 0.5f * 3.14159265f / 180.0f);
            float key[8]; memcpy(key, hdr + 1, 8 * sizeof(float));
            int hit = -1, slot = -1;
            for (int i = 0; i < NCACHE; i++) {
                if (CACHE[i].used && memcmp(CACHE[i].key, key, sizeof(key)) == 0) hit = i;
                if (!CACHE[i].used && slot < 0) slot = i;
            }
            if (hit >= 0) { bg_col = CACHE[hit].col; bg_depth = CACHE[hit].depth; bg_ground = CACHE[hit].ground; continue; }
            if (slot < 0) slot = 0;
            if (!CACHE[slot].col) {
                CACHE[slot].col = malloc(sizeof(V) * W * H); CACHE[slot].depth = malloc(sizeof(float) * W * H);
                CACHE[slot].ground = malloc(W * H);
            }
            memcpy(CACHE[slot].key, key, sizeof(key)); CACHE[slot].used = 1;
            bg_col = CACHE[slot].col; bg_depth = CACHE[slot].depth; bg_ground = CACHE[slot].ground;
            render_static();
            continue;
        }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) col[y * W + x] = trace_dyn(x + 0.5f, y + 0.5f, x, y, &ids[y * W + x]);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int i = y * W + x, id = ids[i];
                int edge = (x > 0 && ids[i - 1] != id) || (x < W - 1 && ids[i + 1] != id) ||
                           (y > 0 && ids[i - W] != id) || (y < H - 1 && ids[i + W] != id);
                V c = col[i];
                if (edge) {
                    int t;
                    c = add(add(trace_dyn(x + 0.25f, y + 0.25f, x, y, &t), trace_dyn(x + 0.75f, y + 0.25f, x, y, &t)),
                            add(trace_dyn(x + 0.25f, y + 0.75f, x, y, &t), trace_dyn(x + 0.75f, y + 0.75f, x, y, &t)));
                    c = mul(c, 0.25f);
                }
                out[i * 3] = (unsigned char)(clampf(c.x, 0, 1) * 255.0f + 0.5f);
                out[i * 3 + 1] = (unsigned char)(clampf(c.y, 0, 1) * 255.0f + 0.5f);
                out[i * 3 + 2] = (unsigned char)(clampf(c.z, 0, 1) * 255.0f + 0.5f);
            }
        fwrite(out, 1, (size_t)W * H * 3, stdout);
        fflush(stdout);
    }
    return 0;
}
