// Phong Illumination Visualizer (WebGPU)
// Renders a sphere lit with the Phong model (ambient + diffuse + specular).
// Per-pixel lighting in WGSL; trackball camera (drag/scroll); sliders and
// buttons change the lighting parameters and which term is displayed.

let device, context, pipeline, vertexBuffer, indexBuffer, indexCount, depthTexture;
const canvas = document.getElementById("gpu-canvas");

// Camera parameters
let camDir = [0, Math.sin(0.3), Math.cos(0.3)];
let camUp = [0, Math.cos(0.3), -Math.sin(0.3)];
let camDist = 5;
let dragging = false, lastX = 0, lastY = 0;

// Phong lighting parameters
// 0 ambient, 1 diffuse, 2 specular, 3 full Phong
let mode = 3;
const lightPos = [3, 3, 4], lightColor = [1, 1, 1], objColor = [0.8, 0.2, 0.2];
let ka = 0.2, kd = 0.8, ks = 0.6, shininess = 32;
const modeNames = ["Ambient", "Diffuse", "Specular", "Phong"];

// Sphere layouts for the single and cluster scenes
const layouts = {
    single: [{ pos: [0, 0, 0], scale: 1.0 }],
    cluster: [
        { pos: [-0.9, -0.5, 0.0], scale: 1.0 },
        { pos: [0.9, -0.5, 0.0], scale: 1.0 },
        { pos: [0.0, 1.0, 0.0], scale: 1.0 },
    ],
};
let spheres = layouts.single;
let objBuffers = [], objBindGroups = [];

// Rodrigues' rotation formula for rotating a vector v around an axis by a given angle
const vcross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vdot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vnorm = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
function rotateAround(v, axis, angle) {
    const c = Math.cos(angle), s = Math.sin(angle), k = vdot(axis, v) * (1 - c);
    const w = vcross(axis, v);
    return [0, 1, 2].map(i => v[i] * c + w[i] * s + axis[i] * k);
}

function perspective(fov, aspect, near, far) {
    const f = 1.0 / Math.tan(fov / 2); // fov is in radians
    return [
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, far / (near - far), -1,
        0, 0, (near * far) / (near - far), 0
    ];
}

function lookAt(eye, target, up) {
    const z = vnorm(eye.map((v, i) => v - target[i]));
    const x = vnorm(vcross(up, z));
    const y = vcross(z, x);

    // Keep the matrix in column-major order for WGSL.
    return [
        x[0], y[0], z[0], 0,
        x[1], y[1], z[1], 0,
        x[2], y[2], z[2], 0,
        -vdot(x, eye), -vdot(y, eye), -vdot(z, eye), 1
    ];
}

function multiplyMatrices(a, b) {
    const result = new Array(16).fill(0);
    // i is the output column and j is the row in column-major storage.
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            for (let k = 0; k < 4; k++) {
                result[i * 4 + j] += a[k * 4 + j] * b[i * 4 + k];
            }
        }
    }
    return result;
}

function createSphere(latBands, lonBands) {
    const vertices = [];
    const indices = [];

    for (let latNumber = 0; latNumber <= latBands; latNumber++) {
        const theta = latNumber * Math.PI / latBands;
        // Include both ends so the longitude seam closes.
        for (let lonNumber = 0; lonNumber <= lonBands; lonNumber++) {
            const phi = lonNumber * 2 * Math.PI / lonBands;
            const x = Math.sin(theta) * Math.cos(phi);
            const y = Math.cos(theta);
            const z = Math.sin(theta) * Math.sin(phi);
            vertices.push(x, y, z);
        }
    }

    // Split each grid cell into two triangles.
    for (let latNumber = 0; latNumber < latBands; latNumber++) {
        for (let lonNumber = 0; lonNumber < lonBands; lonNumber++) {
            const i1 = latNumber * (lonBands + 1) + lonNumber;
            const i2 = i1 + 1;
            const i3 = (latNumber + 1) * (lonBands + 1) + lonNumber;
            const i4 = i3 + 1;
            indices.push(i1, i2, i3);
            indices.push(i2, i4, i3);
        }
    }

    return { vertices, indices };
}

function setCanvasSize(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
}

async function init() {
    if (!navigator.gpu) {
        console.error("WebGPU is not supported in this browser.");
        return;
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        console.error("Failed to get GPU adapter.");
        return;
    }

    device = await adapter.requestDevice();
    context = canvas.getContext("webgpu");
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    setCanvasSize(canvas);

    context.configure({
        device: device,
        format: canvasFormat,
        alphaMode: "premultiplied",
    });

    depthTexture = device.createTexture({
        size: [canvas.width, canvas.height, 1],
        format: "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    // WGSL shader code for vertex and fragment stages
    const shaderCode = `
    struct Uniforms {
        mvp : mat4x4f,
        model : mat4x4f,
        lightPos : vec4f,
        camPos : vec4f,
        lightColor : vec4f,
        params : vec4f,   // x=ka, y=kd, z=ks, w=shininess
        mode : vec4f,     // x = 0 ambient, 1 diffuse, 2 specular, 3 phong
        objColor : vec4f
    };
    @group(0) @binding(0) var<uniform> u : Uniforms;

    struct VSOut {
        @builtin(position) clip : vec4f,
        @location(0) worldPos : vec3f,
        @location(1) normal : vec3f
    };

    @vertex
    fn vs(@location(0) pos: vec3f) -> VSOut {
        var o : VSOut;
        // Clip space is for drawing; lighting uses the world-space values below.
        o.clip = u.mvp * vec4f(pos, 1);
        o.worldPos = (u.model * vec4f(pos, 1)).xyz;
        o.normal = (u.model * vec4f(pos, 0)).xyz; // Unit-sphere position is its normal; scale is uniform.
        return o;
    }

    @fragment
    fn fs(i: VSOut) -> @location(0) vec4f {
        let N = normalize(i.normal);
        let L = normalize(u.lightPos.xyz - i.worldPos);
        let V = normalize(u.camPos.xyz - i.worldPos);
        let R = reflect(-L, N);

        // Ambient is constant; diffuse uses N dot L and specular uses the reflected light.
        let nl = max(dot(N, L), 0.0);
        let ambient  = u.params.x * u.lightColor.rgb * u.objColor.rgb;
        let diffuse  = u.params.y * nl * u.lightColor.rgb * u.objColor.rgb;
        var specular = vec3f(0);
        // Back-facing surfaces should not receive a specular highlight.
        if (nl > 0.0) {
            specular = u.params.z * pow(max(dot(R, V), 0.0), u.params.w) * u.lightColor.rgb;
        }

        var c = ambient + diffuse + specular;
        if (u.mode.x < 0.5) { c = ambient; }
        else if (u.mode.x < 1.5) { c = diffuse; }
        else if (u.mode.x < 2.5) { c = specular; }
        return vec4f(clamp(c, vec3f(0), vec3f(1)), 1);
    }`;

    const module = device.createShaderModule({ code: shaderCode });

    pipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: {
            module: module,
            entryPoint: "vs",
            buffers: [{
                arrayStride: 12,
                attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
            }],
        },
        fragment: {
            module: module,
            entryPoint: "fs",
            targets: [{ format: canvasFormat }],
        },
        depthStencil: {
            format: "depth24plus",
            depthWriteEnabled: true,
            depthCompare: "less",
        },
    });

    const sphere = createSphere(32, 32);
    const vert = new Float32Array(sphere.vertices);
    const idx = new Uint16Array(sphere.indices);

    vertexBuffer = device.createBuffer({
        size: vert.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vertexBuffer, 0, vert);

    indexBuffer = device.createBuffer({
        size: idx.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(indexBuffer, 0, idx);
    indexCount = idx.length;

    for (let i = 0; i < layouts.cluster.length; i++) {
        const buf = device.createBuffer({
            size: 224,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        objBuffers.push(buf);
        objBindGroups.push(device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: buf } }],
        }));
    }
    render();
}

function render() {
    const proj = perspective(Math.PI / 4, canvas.width / canvas.height, 0.1, 100);

    // Compute the camera's eye position based on its direction and distance
    const eye = camDir.map(v => v * camDist);
    const view = lookAt(eye, [0, 0, 0], camUp);

    const data = new Float32Array(56); // Two mat4s and six vec4s, matching Uniforms above.
    data.set([...lightPos, 1], 32);
    data.set([...eye, 1], 36);
    data.set([...lightColor, 1], 40);
    data.set([ka, kd, ks, shininess], 44);
    data.set([mode, 0, 0, 0], 48);
    data.set([...objColor, 1], 52);

    // Separate buffers keep each sphere's transforms available to its draw.
    spheres.forEach((s, i) => {
        const k = s.scale;
        const model = [k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0, s.pos[0], s.pos[1], s.pos[2], 1]; // Column-major: scale diagonal, translation last column.
        data.set(multiplyMatrices(proj, multiplyMatrices(view, model)), 0);
        data.set(model, 16);
        device.queue.writeBuffer(objBuffers[i], 0, data);
    });

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginRenderPass({
        colorAttachments: [
            {
                view: context.getCurrentTexture().createView(),
                clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 0.0 },
                loadOp: "clear",
                storeOp: "store"
            }
        ],
        depthStencilAttachment: {
            view: depthTexture.createView(),
            depthClearValue: 1.0,
            depthLoadOp: "clear",
            depthStoreOp: "store",
        }
    });
    passEncoder.setPipeline(pipeline);
    passEncoder.setVertexBuffer(0, vertexBuffer);
    passEncoder.setIndexBuffer(indexBuffer, "uint16");
    for (let i = 0; i < spheres.length; i++) {
        passEncoder.setBindGroup(0, objBindGroups[i]);
        passEncoder.drawIndexed(indexCount);
    }
    passEncoder.end();
    device.queue.submit([commandEncoder.finish()]);
}

function setMode(m) {
    mode = m;
    document.getElementById("status").textContent = modeNames[m] + " view";
    const eq = ["I = ka·Ia", "I = kd·(N·L)", "I = ks·(R·V)^n", "I = ka·Ia + kd·(N·L) + ks·(R·V)^n"];
    document.getElementById("equation").textContent = eq[m];
    if (device) render();
}
document.getElementById("ambient-view-button").onclick = () => setMode(0);
document.getElementById("diffuse-view-button").onclick = () => setMode(1);
document.getElementById("specular-view-button").onclick = () => setMode(2);
document.getElementById("phong-view-button").onclick = () => setMode(3);

// Handle mouse events for camera control
canvas.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener("mouseup", () => { dragging = false; });

window.addEventListener("mousemove", e => {
    if (!dragging || !device) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;

    // Horizontal drag, rotate around the camera's own up axis
    camDir = rotateAround(camDir, camUp, -dx * 0.005);
    // Vertical drag, rotate around the camera's right axis (up x dir)
    const right = vnorm(vcross(camUp, camDir));
    camDir = rotateAround(camDir, right, -dy * 0.005);
    camUp = rotateAround(camUp, right, -dy * 0.005);

    // Keep the camera axes perpendicular after each drag.
    camDir = vnorm(camDir);
    camUp = vnorm(camUp.map((v, i) => v - vdot(camUp, camDir) * camDir[i]));

    lastX = e.clientX; lastY = e.clientY;
    render();
});

canvas.addEventListener("wheel", e => {
    e.preventDefault();
    camDist *= Math.exp(e.deltaY * 0.001); // Multiplicative zoom feels even at all distances
    camDist = Math.max(1.5, Math.min(20, camDist)); // Keep the camera outside the sphere and in the far plane
    if (device) render();
}, { passive: false });

function bindSlider(id, apply) {
    const el = document.getElementById(id);
    const out = document.getElementById(id + "-val");
    const update = () => {
        const v = parseFloat(el.value);
        out.textContent = v;
        apply(v);
        if (device) render();
    };
    el.addEventListener("input", update);
    out.textContent = el.value;
}

bindSlider("lx", v => lightPos[0] = v);
bindSlider("ly", v => lightPos[1] = v);
bindSlider("lz", v => lightPos[2] = v);
bindSlider("ka", v => ka = v);
bindSlider("kd", v => kd = v);
bindSlider("ks", v => ks = v);
bindSlider("shin", v => shininess = v);

// Convert a hex color string to an RGB array with values in [0, 1].
function hexToRgb(h) {
    return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
}
document.getElementById("lcolor").addEventListener("input", e => {
    lightColor.splice(0, 3, ...hexToRgb(e.target.value));
    if (device) render();
});
document.getElementById("ocolor").addEventListener("input", e => {
    objColor.splice(0, 3, ...hexToRgb(e.target.value));
    if (device) render();
});

// The depth texture must match the resized canvas.
window.addEventListener("resize", () => {
    if (!device) return;
    setCanvasSize(canvas);
    depthTexture.destroy();
    depthTexture = device.createTexture({
        size: [canvas.width, canvas.height, 1],
        format: "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    render();
});

canvas.addEventListener("dblclick", () => {
    camDir = [0, Math.sin(0.3), Math.cos(0.3)];
    camUp = [0, Math.cos(0.3), -Math.sin(0.3)];
    camDist = 5;
    render();
});

function setScene(name) {
    spheres = layouts[name];
    if (device) render();
}
document.getElementById("single-button").onclick = () => setScene("single");
document.getElementById("cluster-button").onclick = () => setScene("cluster");

init();