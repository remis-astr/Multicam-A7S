'use strict';
/**
 * LiveWarpGL — redressement et mini-stack du Direct par la carte graphique
 * (WebGL2), pour les grandes images (Lune en pleine résolution : 2 Mpx
 * affichés) ; le calcul des points reste dans live_dewarp.js.
 */
const VS = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0., 1.); }`;
// out(x) = img(x + o + champ(x)) ; champ : grille interpolée, en px de l'image
const FS_WARP = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D img, grid; uniform vec2 size, o; uniform float G, off; uniform bool flip; out vec4 c;
void main(){
  vec2 p = gl_FragCoord.xy - .5; if (flip) p.y = size.y - 1. - p.y;
  ivec2 n = textureSize(grid, 0);
  vec2 g = clamp((p - off) / G, vec2(0.), vec2(n) - 1.001); ivec2 i = ivec2(g); vec2 f = g - vec2(i);
  vec2 d = mix(mix(texelFetch(grid, i, 0).xy, texelFetch(grid, i + ivec2(1, 0), 0).xy, f.x),
               mix(texelFetch(grid, i + ivec2(0, 1), 0).xy, texelFetch(grid, i + ivec2(1, 1), 0).xy, f.x), f.y);
  c = vec4(texture(img, (p + d + o + .5) / size).rgb, 1.);
}`;
const FS_ADD = `#version 300 es
precision highp float; uniform sampler2D img; uniform float k; out vec4 c;
void main(){ c = vec4(texelFetch(img, ivec2(gl_FragCoord.xy), 0).rgb * k, 1.); }`;
const FS_SHOW = `#version 300 es
precision highp float; uniform sampler2D img; uniform float h; out vec4 c;
void main(){ c = vec4(texelFetch(img, ivec2(gl_FragCoord.x, h - gl_FragCoord.y), 0).rgb, 1.); }`;

export class LiveWarpGL {
    /** Lève une erreur si WebGL2 manque (le code appelant passe sur le CPU). */
    constructor(w, h) {
        this.canvas = document.createElement('canvas');
        this.canvas.width = this.w = w; this.canvas.height = this.h = h;
        const gl = this.gl = this.canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
        if (!gl) throw new Error('WebGL2 indisponible');
        this.canStack = !!gl.getExtension('EXT_color_buffer_float');
        this.warpP = this._program(FS_WARP, ['img', 'grid', 'size', 'o', 'G', 'off', 'flip']);
        this.addP = this._program(FS_ADD, ['img', 'k']);
        this.showP = this._program(FS_SHOW, ['img', 'h']);
        gl.bindVertexArray(gl.createVertexArray());
        this.src = this._texture(gl.LINEAR);
        this.grid = this._texture(gl.NEAREST);
        this.fbo = gl.createFramebuffer();
        this.layers = []; this.free = []; this.sum = null;
        gl.viewport(0, 0, w, h);
    }

    get lost() { return this.gl.isContextLost(); }

    _program(fs, names) {
        const gl = this.gl, p = gl.createProgram();
        for (const [type, code] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) {
            const s = gl.createShader(type);
            gl.shaderSource(s, code); gl.compileShader(s); gl.attachShader(p, s);
        }
        gl.linkProgram(p);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
        const u = {};
        for (const n of names) u[n] = gl.getUniformLocation(p, n);
        return { p, u };
    }

    _texture(filter) {
        const gl = this.gl, t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter],
                              [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
        return t;
    }

    _target(tex) {
        const gl = this.gl;
        gl.bindFramebuffer(gl.FRAMEBUFFER, tex ? this.fbo : null);
        if (tex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    }

    resetStack() { this.free.push(...this.layers.splice(0)); }

    /** Libère la mémoire graphique tout de suite. */
    destroy() { this.gl.getExtension('WEBGL_lose_context')?.loseContext(); }

    /**
     * Redresse le contenu de ctx sur place. F = { xy (décalages x, y entrelacés),
     * nx, ny, G (pas), off (position du premier nœud), o } en px de l'image ;
     * stackN > 0 : moyenne des stackN dernières images redressées.
     * Renvoie le nombre d'images empilées.
     */
    draw(ctx, F, stackN) {
        const gl = this.gl, W = this.warpP;
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.grid);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, F.nx, F.ny, 0, gl.RG, gl.FLOAT, F.xy);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.src);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, ctx.canvas);
        let layer = null;
        if (stackN) {
            while (this.layers.length >= stackN) this.free.push(this.layers.shift());
            layer = this.free.pop();
            if (!layer) {
                layer = this._texture(gl.NEAREST);
                gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, this.w, this.h);
            }
            this.layers.push(layer);
            for (const t of this.free.splice(0)) gl.deleteTexture(t);
            gl.bindTexture(gl.TEXTURE_2D, this.src);
        }
        this._target(layer);
        gl.useProgram(W.p);
        gl.uniform1i(W.u.img, 0); gl.uniform1i(W.u.grid, 1);
        gl.uniform2f(W.u.size, this.w, this.h); gl.uniform2f(W.u.o, F.o.x, F.o.y);
        gl.uniform1f(W.u.G, F.G); gl.uniform1f(W.u.off, F.off); gl.uniform1i(W.u.flip, layer ? 0 : 1);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        if (layer) {
            if (!this.sum) { this.sum = this._texture(gl.NEAREST); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, this.w, this.h); }
            this._target(this.sum);
            gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
            gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
            gl.useProgram(this.addP.p);
            gl.uniform1i(this.addP.u.img, 0); gl.uniform1f(this.addP.u.k, 1 / this.layers.length);
            for (const t of this.layers) { gl.bindTexture(gl.TEXTURE_2D, t); gl.drawArrays(gl.TRIANGLES, 0, 3); }
            gl.disable(gl.BLEND);
            this._target(null);
            gl.useProgram(this.showP.p);
            gl.uniform1i(this.showP.u.img, 0); gl.uniform1f(this.showP.u.h, this.h);
            gl.bindTexture(gl.TEXTURE_2D, this.sum);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        ctx.drawImage(this.canvas, 0, 0);
        return this.layers.length;
    }
}
