// Phong Illumination Visualizer (WebGPU)
// Renders a sphere lit with the Phong model (ambient + diffuse + specular).

let device, context, pipeline, vertexBuffer, indexBuffer, indexCount, depthTexture;
let uniformBuffer, bindGroup;
const canvas = document.getElementById("gpu-canvas");

// Camera parameters
let camDir = [0, Math.sin(0.3), Math.cos(0.3)];
let camUp = [0, Math.cos(0.3), -Math.sin(0.3)];
let camDist = 5;

// Phong lighting parameters
// 0 ambient, 1 diffuse, 2 specular, 3 full Phong
let mode = 3;
const lightPos = [3, 3, 4], lightColor = [1, 1, 1], objColor = [0.8, 0.2, 0.2];
let ka = 0.2, kd = 0.8, ks = 0.6, shininess = 32;

// Vector helpers
const vcross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vdot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vnorm = a => { const l = Math.hypot(...a); return a.map(v => v / l); };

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

    uniformBuffer = device.createBuffer({
        size: 224,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
    });

    render();
}

function render() {
    const proj = perspective(Math.PI / 4, canvas.width / canvas.height, 0.1, 1