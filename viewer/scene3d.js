import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const MAX_IN_FLIGHT = 1024;
const MAX_MUSCLE_WAVES = 8192;

export function createNerveScene(containerEl) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x0b1120, 1);
  containerEl.appendChild(renderer.domElement);

  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(42, 1, 0.5, 3000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 20;
  controls.maxDistance = 1200;

  const ambient = new THREE.AmbientLight(0xcbd5e1, 0.75);
  scene.add(ambient);

  const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
  dirLight.position.set(-80, 180, 140);
  scene.add(dirLight);

  const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.35);
  fillLight.position.set(160, -90, -120);
  scene.add(fillLight);

  const grid = new THREE.GridHelper(700, 28, 0x334155, 0x1e293b);
  grid.position.set(-110, -34, 0);
  scene.add(grid);

  const worldGroup = new THREE.Group();
  scene.add(worldGroup);

  const defaultCamPos = new THREE.Vector3(-90, 95, 290);
  const defaultTarget = new THREE.Vector3(-85, -4, 0);

  let dataState = null;
  let apMesh = null;
  let nmjMesh = null;
  let waveMesh = null;
  let elecMesh = null;
  let rimMesh = null;
  let cathMesh = null;
  let cathRim = null;
  let v2ElecMesh = null;
  let v2RimMesh = null;
  let v2CathMesh = null;
  let v2CathRim = null;
  let shiftLineMesh = null;
  let retestVisitMode = "both";
  let fiberLineMeshes = [];
  let nativeFiberEntries = [];
  let sproutLineMesh = null;
  let fibersVisible = true;
  let highlightSprouts = true;
  let apGeo = null;
  let apMat = null;
  let nmjGeo = null;
  let nmjMat = null;
  let waveGeo = null;
  let waveMat = null;
  let animHandle = null;

  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();
  const flashColor = new THREE.Color(0xfef08a);
  const elecNeutralColor = new THREE.Color(0x475569);
  const elecNegColor = new THREE.Color(0x38bdf8);
  const elecV2Color = new THREE.Color(0xf472b6);
  const elecPosColor = new THREE.Color(0xf97316);
  const lastPosition = new THREE.Vector3();

  function clearWorld() {
    while (worldGroup.children.length > 0) {
      const obj = worldGroup.children.pop();
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) {
          obj.material.forEach((m) => m.dispose());
        } else {
          obj.material.dispose();
        }
      }
    }
    apMesh = null;
    nmjMesh = null;
    waveMesh = null;
    elecMesh = null;
    rimMesh = null;
    cathMesh = null;
    cathRim = null;
    v2ElecMesh = null;
    v2RimMesh = null;
    v2CathMesh = null;
    v2CathRim = null;
    shiftLineMesh = null;
    fiberLineMeshes = [];
    nativeFiberEntries = [];
    sproutLineMesh = null;
    apGeo = null;
    apMat = null;
    nmjGeo = null;
    nmjMat = null;
    waveGeo = null;
    waveMat = null;
    dataState = null;
  }

  function resetCamera() {
    camera.position.copy(defaultCamPos);
    controls.target.copy(defaultTarget);
    controls.update();
  }

  function resize() {
    const rect = containerEl.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  function loadScene(scene3d, buffers) {
    clearWorld();
    if (!scene3d || !buffers.axonPaths) return;

    const {
      axonPaths,
      unitType,
      spikeUnit,
      spikeSample,
      nmjSample,
      axonDelayMs,
      fsHz,
      nSamples,
      fiberGeom,
      fiberMu,
      fiberReinnervated,
      electrodePos,
      v2ElectrodePos,
      emgMono,
    } = buffers;
    const nUnits = scene3d.n_units;
    const nPoints = scene3d.n_path_points;
    const types = scene3d.types || [
      { id: 0, label: "Type S", color: "#38bdf8" },
      { id: 1, label: "Type FR", color: "#34d399" },
      { id: 2, label: "Type FF", color: "#f472b6" },
    ];
    const typeColors = new Map(types.map((t) => [t.id, new THREE.Color(t.color)]));

    const muscle = scene3d.muscle || { x_start: 0, x_end: 140, radius: 18, iz_center: 70 };
    const mLen = muscle.x_end - muscle.x_start;
    const mCenterX = 0.5 * (muscle.x_start + muscle.x_end);

    // 1. Proximal spinal root marker (centered at start of trunk).
    const rootX = scene3d.nerve?.trunk_x_start ?? -360;
    const rootZ = nUnits > 0 ? axonPaths[2] : -24;
    const rootGeo = new THREE.SphereGeometry(Math.max(2.5, muscle.radius * 0.28), 16, 12);
    const rootMat = new THREE.MeshStandardMaterial({
      color: 0xa78bfa,
      emissive: 0x4c1d95,
      emissiveIntensity: 0.7,
      roughness: 0.35,
    });
    const rootMesh = new THREE.Mesh(rootGeo, rootMat);
    rootMesh.position.set(rootX, 0, rootZ);
    worldGroup.add(rootMesh);

    // Optional stimulating cathode probe above nerve trunk (Step 6+ CMAP scan) + Visit-2 retest cathode.
    const shiftCoords = [];
    if (scene3d.cathode && Array.isArray(scene3d.cathode.pos_mm)) {
      const [cx, cy, cz] = scene3d.cathode.pos_mm;
      const cRad = scene3d.cathode.radius_mm ?? 3.0;
      const cathGeo = new THREE.CylinderGeometry(cRad, cRad, 1.6, 24);
      const cathMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
      cathMesh = new THREE.Mesh(cathGeo, cathMat);
      cathMesh.position.set(cx, cy + 0.8, cz);
      worldGroup.add(cathMesh);

      const cathRimGeo = new THREE.TorusGeometry(cRad + 0.3, 0.22, 8, 28);
      const cathRimMat = new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.85 });
      cathRim = new THREE.Mesh(cathRimGeo, cathRimMat);
      cathRim.rotation.x = Math.PI / 2;
      cathRim.position.set(cx, cy + 0.2, cz);
      worldGroup.add(cathRim);

      if (Array.isArray(scene3d.cathode.v2_pos_mm)) {
        const [cx2, cy2, cz2] = scene3d.cathode.v2_pos_mm;
        const v2CathGeo = new THREE.CylinderGeometry(cRad, cRad, 1.6, 24);
        const v2CathMat = new THREE.MeshBasicMaterial({ color: 0xf472b6, transparent: true, opacity: 0.85 });
        v2CathMesh = new THREE.Mesh(v2CathGeo, v2CathMat);
        v2CathMesh.position.set(cx2, cy2 + 0.8, cz2);
        worldGroup.add(v2CathMesh);

        const v2CathRimGeo = new THREE.TorusGeometry(cRad + 0.35, 0.24, 8, 28);
        const v2CathRimMat = new THREE.MeshBasicMaterial({ color: 0xfbcfe8, transparent: true, opacity: 0.9 });
        v2CathRim = new THREE.Mesh(v2CathRimGeo, v2CathRimMat);
        v2CathRim.rotation.x = Math.PI / 2;
        v2CathRim.position.set(cx2, cy2 + 0.2, cz2);
        worldGroup.add(v2CathRim);

        shiftCoords.push(cx, cy + 1.0, cz, cx2, cy2 + 1.0, cz2);
      }
    }

    // 2. Translucent target muscle belly cylinder + innervation zone ring (stretched sideways if the muscle is flat).
    const flat = muscle.width_ratio || 1.0;

    const muscleGeo = new THREE.CylinderGeometry(muscle.radius, muscle.radius, mLen, 28, 1, true);
    const muscleMat = new THREE.MeshPhongMaterial({
      color: 0xf43f5e,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const muscleMesh = new THREE.Mesh(muscleGeo, muscleMat);
    muscleMesh.rotation.z = -Math.PI / 2;
    muscleMesh.position.set(mCenterX, 0, 0);
    muscleMesh.scale.z = flat;
    worldGroup.add(muscleMesh);

    const wireGeo = new THREE.EdgesGeometry(new THREE.CylinderGeometry(muscle.radius, muscle.radius, mLen, 16, 4));
    const wireMat = new THREE.LineBasicMaterial({ color: 0xfb7185, transparent: true, opacity: 0.18 });
    const wireMesh = new THREE.LineSegments(wireGeo, wireMat);
    wireMesh.rotation.z = -Math.PI / 2;
    wireMesh.position.set(mCenterX, 0, 0);
    wireMesh.scale.z = flat;
    worldGroup.add(wireMesh);

    const izGeo = new THREE.TorusGeometry(muscle.radius + 0.6, 0.45, 10, 40);
    const izMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.55 });
    const izMesh = new THREE.Mesh(izGeo, izMat);
    izMesh.rotation.y = Math.PI / 2;
    izMesh.position.set(muscle.iz_center, 0, 0);
    izMesh.scale.x = flat;
    worldGroup.add(izMesh);

    // 3. Batch axon polylines by motor unit type into 3 LineSegments meshes.
    const segBuckets = new Map();
    for (const t of types) segBuckets.set(t.id, []);

    for (let u = 0; u < nUnits; u++) {
      const tid = unitType && u < unitType.length ? unitType[u] : 0;
      let arr = segBuckets.get(tid);
      if (!arr) {
        arr = [];
        segBuckets.set(tid, arr);
      }
      const base = u * nPoints * 3;
      for (let p = 0; p < nPoints - 1; p++) {
        const i0 = base + p * 3;
        const i1 = i0 + 3;
        arr.push(
          axonPaths[i0], axonPaths[i0 + 1], axonPaths[i0 + 2],
          axonPaths[i1], axonPaths[i1 + 1], axonPaths[i1 + 2]
        );
      }
    }

    for (const [tid, coords] of segBuckets.entries()) {
      if (coords.length === 0) continue;
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(coords, 3));
      const lineMat = new THREE.LineBasicMaterial({
        color: typeColors.get(tid) || 0x38bdf8,
        transparent: true,
        opacity: 0.34,
      });
      worldGroup.add(new THREE.LineSegments(lineGeo, lineMat));
    }

    // 4. Distal NMJ terminal instanced mesh.
    nmjGeo = new THREE.SphereGeometry(0.7, 10, 8);
    nmjMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    nmjMesh = new THREE.InstancedMesh(nmjGeo, nmjMat, nUnits);
    nmjMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    const nmjPositions = new Float32Array(nUnits * 3);
    for (let u = 0; u < nUnits; u++) {
      const endIdx = (u * nPoints + (nPoints - 1)) * 3;
      const x = axonPaths[endIdx];
      const y = axonPaths[endIdx + 1];
      const z = axonPaths[endIdx + 2];
      nmjPositions[u * 3] = x;
      nmjPositions[u * 3 + 1] = y;
      nmjPositions[u * 3 + 2] = z;

      dummy.position.set(x, y, z);
      dummy.scale.setScalar(1.0);
      dummy.updateMatrix();
      nmjMesh.setMatrixAt(u, dummy.matrix);
      const tid = unitType && u < unitType.length ? unitType[u] : 0;
      nmjMesh.setColorAt(u, typeColors.get(tid) || tmpColor.set(0x38bdf8));
    }
    nmjMesh.instanceMatrix.needsUpdate = true;
    if (nmjMesh.instanceColor) nmjMesh.instanceColor.needsUpdate = true;
    worldGroup.add(nmjMesh);

    // 5. Pre-allocated instanced mesh for live propagating action potential pulses.
    apGeo = new THREE.SphereGeometry(1.35, 10, 8);
    apMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    apMesh = new THREE.InstancedMesh(apGeo, apMat, MAX_IN_FLIGHT);
    apMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    dummy.position.set(0, 0, 0);
    dummy.scale.setScalar(1.0);
    dummy.updateMatrix();
    apMesh.setMatrixAt(0, dummy.matrix);
    apMesh.setColorAt(0, tmpColor.set(0xffffff));
    apMesh.count = 0;
    apMesh.frustumCulled = false;
    worldGroup.add(apMesh);

    // 6. Optional 3D muscle fibers + bidirectional IAP wave instanced mesh (Step 4+).
    let hasFibers = false;
    let fibersByUnit = null;
    if (fiberGeom && fiberMu && fiberMu.length > 0) {
      hasFibers = true;
      const nDispFibers = fiberMu.length;
      const fiberBuckets = new Map();
      const sproutCoords = [];
      const hasSprouts = Boolean(fiberReinnervated && fiberReinnervated.length === nDispFibers);
      const countsPerMu = new Int32Array(nUnits);
      for (const t of types) fiberBuckets.set(t.id, []);

      for (let f = 0; f < nDispFibers; f++) {
        const u = fiberMu[f];
        if (u >= 0 && u < nUnits) countsPerMu[u] += 1;
        const g = f * 6;
        const xStart = fiberGeom[g];
        const xEnd = fiberGeom[g + 1];
        const y = fiberGeom[g + 3];
        const z = fiberGeom[g + 4];
        if (hasSprouts && fiberReinnervated[f] > 0) {
          sproutCoords.push(xStart, y, z, xEnd, y, z);
          continue;
        }
        const tid = unitType && u < unitType.length ? unitType[u] : 0;
        let arr = fiberBuckets.get(tid);
        if (!arr) {
          arr = [];
          fiberBuckets.set(tid, arr);
        }
        arr.push(xStart, y, z, xEnd, y, z);
      }

      for (const [tid, coords] of fiberBuckets.entries()) {
        if (coords.length === 0) continue;
        const baseColor = typeColors.get(tid) || new THREE.Color(0x38bdf8);
        const fGeo = new THREE.BufferGeometry();
        fGeo.setAttribute("position", new THREE.Float32BufferAttribute(coords, 3));
        const fMat = new THREE.LineBasicMaterial({
          color: baseColor.clone(),
          transparent: true,
          opacity: 0.16,
        });
        const fLines = new THREE.LineSegments(fGeo, fMat);
        fLines.visible = fibersVisible;
        fiberLineMeshes.push(fLines);
        nativeFiberEntries.push({ mesh: fLines, baseColor });
        worldGroup.add(fLines);
      }

      if (sproutCoords.length > 0) {
        const sGeo = new THREE.BufferGeometry();
        sGeo.setAttribute("position", new THREE.Float32BufferAttribute(sproutCoords, 3));
        const sMat = new THREE.LineBasicMaterial({
          color: 0xfbbf24,
          transparent: true,
          opacity: 0.62,
        });
        sproutLineMesh = new THREE.LineSegments(sGeo, sMat);
        sproutLineMesh.visible = fibersVisible;
        fiberLineMeshes.push(sproutLineMesh);
        worldGroup.add(sproutLineMesh);
      }
      applySproutStyle();

      fibersByUnit = Array.from({ length: nUnits }, (_, u) => new Int32Array(countsPerMu[u]));
      const writeCursor = new Int32Array(nUnits);
      for (let f = 0; f < nDispFibers; f++) {
        const u = fiberMu[f];
        if (u >= 0 && u < nUnits) {
          fibersByUnit[u][writeCursor[u]++] = f;
        }
      }

      const waveLen = scene3d.fibers?.wave_length_mm ?? 7.0;
      const waveThick = Math.max(0.14, Math.min(0.45, muscle.radius * 0.032));
      waveGeo = new THREE.BoxGeometry(waveLen, waveThick, waveThick);
      waveMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      waveMesh = new THREE.InstancedMesh(waveGeo, waveMat, MAX_MUSCLE_WAVES);
      waveMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      dummy.position.set(0, 0, 0);
      dummy.scale.setScalar(1.0);
      dummy.updateMatrix();
      waveMesh.setMatrixAt(0, dummy.matrix);
      waveMesh.setColorAt(0, tmpColor.set(0xffffff));
      waveMesh.count = 0;
      waveMesh.frustumCulled = false;
      worldGroup.add(waveMesh);
    }

    // 7. Optional skin layer and surface EMG electrode discs (Step 5+).
    let hasElectrodes = false;
    let nElectrodes = 0;
    let colorScaleUV = 150.0;
    if (electrodePos && electrodePos.length >= 3 && scene3d.electrodes) {
      hasElectrodes = true;
      nElectrodes = scene3d.electrodes.n_electrodes || Math.floor(electrodePos.length / 3);
      const skinY = scene3d.electrodes.skin_y_mm ?? (muscle.radius + 5.0);
      const elecRadius = scene3d.electrodes.radius_mm ?? 2.5;
      colorScaleUV = Math.max(1.0, scene3d.electrodes.color_scale_uV || 150.0);

      const skinW = mLen + 10.0;
      const skinD = muscle.radius * 2.2 * flat;
      const skinGeo = new THREE.PlaneGeometry(skinW, skinD);
      const skinMat = new THREE.MeshPhongMaterial({
        color: 0x64748b,
        transparent: true,
        opacity: 0.13,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const skinMesh = new THREE.Mesh(skinGeo, skinMat);
      skinMesh.rotation.x = -Math.PI / 2;
      skinMesh.position.set(mCenterX, skinY, 0);
      worldGroup.add(skinMesh);

      const skinEdgeGeo = new THREE.EdgesGeometry(skinGeo);
      const skinEdgeMat = new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.25 });
      const skinEdgeMesh = new THREE.LineSegments(skinEdgeGeo, skinEdgeMat);
      skinEdgeMesh.rotation.x = -Math.PI / 2;
      skinEdgeMesh.position.set(mCenterX, skinY, 0);
      worldGroup.add(skinEdgeMesh);

      const elecGeo = new THREE.CylinderGeometry(elecRadius, elecRadius, 0.9, 24);
      const elecMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      elecMesh = new THREE.InstancedMesh(elecGeo, elecMat, nElectrodes);
      elecMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

      const rimGeo = new THREE.TorusGeometry(elecRadius + 0.18, 0.16, 8, 28);
      const rimMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.85 });
      rimMesh = new THREE.InstancedMesh(rimGeo, rimMat, nElectrodes);

      for (let e = 0; e < nElectrodes; e++) {
        const ex = electrodePos[e * 3];
        const ey = electrodePos[e * 3 + 1];
        const ez = electrodePos[e * 3 + 2];

        dummy.position.set(ex, ey + 0.45, ez);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.setScalar(1.0);
        dummy.updateMatrix();
        elecMesh.setMatrixAt(e, dummy.matrix);
        elecMesh.setColorAt(e, elecNeutralColor);

        dummy.position.set(ex, ey + 0.5, ez);
        dummy.rotation.set(Math.PI / 2, 0, 0);
        dummy.scale.setScalar(1.0);
        dummy.updateMatrix();
        rimMesh.setMatrixAt(e, dummy.matrix);
      }
      dummy.rotation.set(0, 0, 0);
      elecMesh.instanceMatrix.needsUpdate = true;
      if (elecMesh.instanceColor) elecMesh.instanceColor.needsUpdate = true;
      rimMesh.instanceMatrix.needsUpdate = true;
      worldGroup.add(elecMesh);
      worldGroup.add(rimMesh);

      if (v2ElectrodePos && v2ElectrodePos.length >= nElectrodes * 3) {
        const v2ElecGeo = new THREE.CylinderGeometry(elecRadius, elecRadius, 0.9, 24);
        const v2ElecMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.72 });
        v2ElecMesh = new THREE.InstancedMesh(v2ElecGeo, v2ElecMat, nElectrodes);
        v2ElecMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

        const v2RimGeo = new THREE.TorusGeometry(elecRadius + 0.22, 0.2, 8, 28);
        const v2RimMat = new THREE.MeshBasicMaterial({ color: 0xf472b6, transparent: true, opacity: 0.95 });
        v2RimMesh = new THREE.InstancedMesh(v2RimGeo, v2RimMat, nElectrodes);

        for (let e = 0; e < nElectrodes; e++) {
          const ex = v2ElectrodePos[e * 3];
          const ey = v2ElectrodePos[e * 3 + 1];
          const ez = v2ElectrodePos[e * 3 + 2];

          dummy.position.set(ex, ey + 0.52, ez);
          dummy.rotation.set(0, 0, 0);
          dummy.scale.setScalar(1.0);
          dummy.updateMatrix();
          v2ElecMesh.setMatrixAt(e, dummy.matrix);
          v2ElecMesh.setColorAt(e, elecV2Color);

          dummy.position.set(ex, ey + 0.58, ez);
          dummy.rotation.set(Math.PI / 2, 0, 0);
          dummy.scale.setScalar(1.0);
          dummy.updateMatrix();
          v2RimMesh.setMatrixAt(e, dummy.matrix);

          shiftCoords.push(
            electrodePos[e * 3], electrodePos[e * 3 + 1] + 1.0, electrodePos[e * 3 + 2],
            ex, ey + 1.0, ez
          );
        }
        dummy.rotation.set(0, 0, 0);
        v2ElecMesh.instanceMatrix.needsUpdate = true;
        if (v2ElecMesh.instanceColor) v2ElecMesh.instanceColor.needsUpdate = true;
        v2RimMesh.instanceMatrix.needsUpdate = true;
        worldGroup.add(v2ElecMesh);
        worldGroup.add(v2RimMesh);
      }
    }

    if (shiftCoords.length > 0) {
      const shiftGeo = new THREE.BufferGeometry();
      shiftGeo.setAttribute("position", new THREE.Float32BufferAttribute(shiftCoords, 3));
      const shiftMat = new THREE.LineBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.9 });
      shiftLineMesh = new THREE.LineSegments(shiftGeo, shiftMat);
      worldGroup.add(shiftLineMesh);
    }

    // Adjust camera framing cleanly to trunk length + muscle center.
    const spanLen = (scene3d.electrodes ? Math.max(muscle.x_end, electrodePos?.[3] ?? muscle.x_end) : muscle.x_end) - rootX;
    const spanMidX = rootX + 0.5 * spanLen;
    defaultTarget.set(spanMidX, -2, 0);
    defaultCamPos.set(spanMidX + 12, Math.max(48, spanLen * 0.24), Math.max(120, spanLen * 0.62));
    resetCamera();

    dataState = {
      nUnits,
      nPoints,
      axonPaths,
      unitType,
      spikeUnit,
      spikeSample,
      nmjSample,
      axonDelayMs,
      fsHz,
      nSamples: nSamples || 0,
      typeColors,
      nmjPositions,
      nmjActive: new Uint8Array(nUnits),
      hasFibers,
      fiberGeom,
      fibersByUnit,
      hasElectrodes,
      nElectrodes,
      electrodePos,
      v2ElectrodePos: v2ElectrodePos || null,
      emgMono,
      colorScaleUV,
    };
    applyRetestVisitStyle();
  }

  function sampleAxonPosition(u, frac, outVec) {
    const nPoints = dataState.nPoints;
    const paths = dataState.axonPaths;
    const f = Math.min(1, Math.max(0, frac)) * (nPoints - 1);
    const p0 = Math.min(nPoints - 2, Math.floor(f));
    const alpha = f - p0;
    const i0 = (u * nPoints + p0) * 3;
    const i1 = i0 + 3;
    outVec.set(
      paths[i0] + (paths[i1] - paths[i0]) * alpha,
      paths[i0 + 1] + (paths[i1 + 1] - paths[i0 + 1]) * alpha,
      paths[i0 + 2] + (paths[i1 + 2] - paths[i0 + 2]) * alpha
    );
  }

  function updateTime(tSec) {
    if (!dataState || !apMesh || !nmjMesh) {
      return { inFlightCount: 0, nmjFlashCount: 0, muscleWaveCount: 0 };
    }

    const {
      nUnits,
      unitType,
      spikeUnit,
      spikeSample,
      nmjSample,
      axonDelayMs,
      fsHz,
      typeColors,
      nmjPositions,
      nmjActive,
      hasFibers,
      fiberGeom,
      fibersByUnit,
    } = dataState;

    nmjActive.fill(0);
    let inFlightCount = 0;
    let nmjFlashCount = 0;
    let muscleWaveCount = 0;
    const nSpikes = spikeSample ? spikeSample.length : 0;
    const invFs = 1.0 / fsHz;

    for (let k = 0; k < nSpikes; k++) {
      const u = spikeUnit[k];
      const tSoma = spikeSample[k] * invFs;
      const delayS = axonDelayMs[u] * 0.001;
      const tid = unitType && u < unitType.length ? unitType[u] : 0;
      const baseColor = typeColors.get(tid) || tmpColor.set(0x38bdf8);

      if (tSec >= tSoma && tSec <= tSoma + delayS && inFlightCount < MAX_IN_FLIGHT) {
        const frac = delayS > 1e-6 ? (tSec - tSoma) / delayS : 1.0;
        sampleAxonPosition(u, frac, lastPosition);
        dummy.position.copy(lastPosition);
        dummy.scale.setScalar(1.0);
        dummy.updateMatrix();
        apMesh.setMatrixAt(inFlightCount, dummy.matrix);

        tmpColor.copy(baseColor).lerp(flashColor, 0.35);
        apMesh.setColorAt(inFlightCount, tmpColor);
        inFlightCount += 1;
      }

      if (nmjSample) {
        const tNmj = nmjSample[k] * invFs;
        if (tSec >= tNmj && tSec <= tNmj + 0.0018) {
          if (nmjActive[u] === 0) {
            nmjActive[u] = 1;
            nmjFlashCount += 1;
          }
        }

        if (hasFibers && waveMesh && tSec >= tNmj && tSec - tNmj <= 0.055 && muscleWaveCount < MAX_MUSCLE_WAVES) {
          const dtMs = (tSec - tNmj) * 1000.0;
          const fibers = fibersByUnit[u];
          tmpColor.copy(baseColor).lerp(flashColor, 0.25);

          for (let j = 0; j < fibers.length; j++) {
            const g = fibers[j] * 6;
            const xStart = fiberGeom[g];
            const xEnd = fiberGeom[g + 1];
            const xIz = fiberGeom[g + 2];
            const y = fiberGeom[g + 3];
            const z = fiberGeom[g + 4];
            const distMm = dtMs * fiberGeom[g + 5];

            const xDistal = xIz + distMm;
            if (xDistal <= xEnd && muscleWaveCount < MAX_MUSCLE_WAVES) {
              dummy.position.set(xDistal, y, z);
              dummy.scale.setScalar(1.0);
              dummy.updateMatrix();
              waveMesh.setMatrixAt(muscleWaveCount, dummy.matrix);
              waveMesh.setColorAt(muscleWaveCount, tmpColor);
              muscleWaveCount += 1;
            }

            const xProx = xIz - distMm;
            if (xProx >= xStart && muscleWaveCount < MAX_MUSCLE_WAVES) {
              dummy.position.set(xProx, y, z);
              dummy.scale.setScalar(1.0);
              dummy.updateMatrix();
              waveMesh.setMatrixAt(muscleWaveCount, dummy.matrix);
              waveMesh.setColorAt(muscleWaveCount, tmpColor);
              muscleWaveCount += 1;
            }

            if (muscleWaveCount >= MAX_MUSCLE_WAVES) break;
          }
        }
      }
    }

    apMesh.count = inFlightCount;
    apMesh.instanceMatrix.needsUpdate = true;
    if (apMesh.instanceColor && inFlightCount > 0) {
      apMesh.instanceColor.needsUpdate = true;
    }

    if (waveMesh) {
      waveMesh.count = muscleWaveCount;
      waveMesh.instanceMatrix.needsUpdate = true;
      if (waveMesh.instanceColor && muscleWaveCount > 0) {
        waveMesh.instanceColor.needsUpdate = true;
      }
    }

    for (let u = 0; u < nUnits; u++) {
      const idx3 = u * 3;
      dummy.position.set(nmjPositions[idx3], nmjPositions[idx3 + 1], nmjPositions[idx3 + 2]);
      if (nmjActive[u]) {
        dummy.scale.setScalar(2.4);
        nmjMesh.setColorAt(u, flashColor);
      } else {
        dummy.scale.setScalar(1.0);
        const tid = unitType && u < unitType.length ? unitType[u] : 0;
        nmjMesh.setColorAt(u, typeColors.get(tid) || tmpColor.set(0x38bdf8));
      }
      dummy.updateMatrix();
      nmjMesh.setMatrixAt(u, dummy.matrix);
    }
    nmjMesh.instanceMatrix.needsUpdate = true;
    if (nmjMesh.instanceColor) nmjMesh.instanceColor.needsUpdate = true;

    if (dataState.hasElectrodes && elecMesh && dataState.emgMono && dataState.nSamples > 0) {
      const { nElectrodes, electrodePos, emgMono, nSamples, colorScaleUV } = dataState;
      const sampleIdx = Math.min(nSamples - 1, Math.max(0, Math.round(tSec * fsHz)));
      for (let e = 0; e < nElectrodes; e++) {
        const val = emgMono[e * nSamples + sampleIdx];
        const vNorm = Math.max(-1.0, Math.min(1.0, val / colorScaleUV));
        const mag = Math.abs(vNorm);

        if (vNorm >= 0) {
          tmpColor.copy(elecNeutralColor).lerp(elecPosColor, mag);
        } else {
          tmpColor.copy(elecNeutralColor).lerp(elecNegColor, mag);
        }
        elecMesh.setColorAt(e, tmpColor);

        const ex = electrodePos[e * 3];
        const ey = electrodePos[e * 3 + 1];
        const ez = electrodePos[e * 3 + 2];
        const heightScale = 1.0 + 1.4 * mag;
        dummy.position.set(ex, ey + 0.45 * heightScale, ez);
        dummy.scale.set(1.0, heightScale, 1.0);
        dummy.updateMatrix();
        elecMesh.setMatrixAt(e, dummy.matrix);
      }
      elecMesh.instanceMatrix.needsUpdate = true;
      if (elecMesh.instanceColor) elecMesh.instanceColor.needsUpdate = true;
    }

    return { inFlightCount, nmjFlashCount, muscleWaveCount };
  }

  function updateStimulus(stimIdx, firedMask, nUnits, cmapNegPeakMV, maxNegPeakMV) {
    if (!dataState || !nmjMesh || !apMesh || !firedMask) {
      return { activeUnits: 0 };
    }

    const { unitType, typeColors, nmjPositions, hasFibers, fiberGeom, fibersByUnit } = dataState;
    const rowOffset = stimIdx * nUnits;
    let activeUnits = 0;
    let apCount = 0;
    let waveCount = 0;

    for (let u = 0; u < nUnits; u++) {
      const fired = firedMask[rowOffset + u] > 0;
      const tid = unitType && u < unitType.length ? unitType[u] : 0;
      const baseColor = typeColors.get(tid) || tmpColor.set(0x38bdf8);

      const idx3 = u * 3;
      dummy.position.set(nmjPositions[idx3], nmjPositions[idx3 + 1], nmjPositions[idx3 + 2]);
      if (fired) {
        activeUnits += 1;
        dummy.scale.setScalar(1.85);
        tmpColor.copy(baseColor).lerp(flashColor, 0.28);
        nmjMesh.setColorAt(u, tmpColor);

        if (apCount < MAX_IN_FLIGHT) {
          sampleAxonPosition(u, 0.55, lastPosition);
          dummy.position.copy(lastPosition);
          dummy.scale.setScalar(0.95);
          dummy.updateMatrix();
          apMesh.setMatrixAt(apCount, dummy.matrix);
          apMesh.setColorAt(apCount, tmpColor);
          apCount += 1;
        }

        if (hasFibers && waveMesh) {
          const fibers = fibersByUnit[u];
          for (let j = 0; j < fibers.length && waveCount < MAX_MUSCLE_WAVES; j++) {
            const g = fibers[j] * 6;
            const xIz = fiberGeom[g + 2];
            const y = fiberGeom[g + 3];
            const z = fiberGeom[g + 4];
            dummy.position.set(xIz, y, z);
            dummy.scale.set(1.2, 0.9, 0.9);
            dummy.updateMatrix();
            waveMesh.setMatrixAt(waveCount, dummy.matrix);
            waveMesh.setColorAt(waveCount, tmpColor);
            waveCount += 1;
          }
        }
        dummy.position.set(nmjPositions[idx3], nmjPositions[idx3 + 1], nmjPositions[idx3 + 2]);
        dummy.scale.setScalar(1.85);
      } else {
        dummy.scale.setScalar(0.55);
        nmjMesh.setColorAt(u, elecNeutralColor);
      }
      dummy.updateMatrix();
      nmjMesh.setMatrixAt(u, dummy.matrix);
    }

    nmjMesh.instanceMatrix.needsUpdate = true;
    if (nmjMesh.instanceColor) nmjMesh.instanceColor.needsUpdate = true;

    apMesh.count = apCount;
    apMesh.instanceMatrix.needsUpdate = true;
    if (apMesh.instanceColor && apCount > 0) apMesh.instanceColor.needsUpdate = true;

    if (waveMesh) {
      waveMesh.count = waveCount;
      waveMesh.instanceMatrix.needsUpdate = true;
      if (waveMesh.instanceColor && waveCount > 0) waveMesh.instanceColor.needsUpdate = true;
    }

    if (dataState.hasElectrodes && dataState.nElectrodes > 0) {
      const { nElectrodes, electrodePos, v2ElectrodePos } = dataState;
      const normAmp = Math.min(1.0, Math.max(0.0, cmapNegPeakMV / Math.max(1e-4, maxNegPeakMV)));
      if (elecMesh && electrodePos) {
        for (let e = 0; e < nElectrodes; e++) {
          const mag = e === 0 ? normAmp : 0.0;
          tmpColor.copy(elecNeutralColor).lerp(elecNegColor, mag);
          elecMesh.setColorAt(e, tmpColor);

          const ex = electrodePos[e * 3];
          const ey = electrodePos[e * 3 + 1];
          const ez = electrodePos[e * 3 + 2];
          const heightScale = 1.0 + 1.4 * mag;
          dummy.position.set(ex, ey + 0.45 * heightScale, ez);
          dummy.scale.set(1.0, heightScale, 1.0);
          dummy.updateMatrix();
          elecMesh.setMatrixAt(e, dummy.matrix);
        }
        elecMesh.instanceMatrix.needsUpdate = true;
        if (elecMesh.instanceColor) elecMesh.instanceColor.needsUpdate = true;
      }
      if (v2ElecMesh && v2ElectrodePos) {
        const isV2Active = retestVisitMode === "v2";
        for (let e = 0; e < nElectrodes; e++) {
          const mag = e === 0 && isV2Active ? normAmp : (retestVisitMode === "both" ? 0.45 : 0.0);
          tmpColor.copy(elecNeutralColor).lerp(elecV2Color, isV2Active ? mag : 0.75);
          v2ElecMesh.setColorAt(e, tmpColor);

          const ex = v2ElectrodePos[e * 3];
          const ey = v2ElectrodePos[e * 3 + 1];
          const ez = v2ElectrodePos[e * 3 + 2];
          const heightScale = isV2Active ? 1.0 + 1.4 * mag : 1.0;
          dummy.position.set(ex, ey + 0.52 * heightScale, ez);
          dummy.scale.set(1.0, heightScale, 1.0);
          dummy.updateMatrix();
          v2ElecMesh.setMatrixAt(e, dummy.matrix);
        }
        v2ElecMesh.instanceMatrix.needsUpdate = true;
        if (v2ElecMesh.instanceColor) v2ElecMesh.instanceColor.needsUpdate = true;
      }
    }

    return { activeUnits };
  }

  function applyRetestVisitStyle() {
    const showV1 = retestVisitMode !== "v2";
    const showV2 = retestVisitMode !== "v1";
    const isOverlay = retestVisitMode === "both";
    if (elecMesh) elecMesh.visible = showV1;
    if (rimMesh) rimMesh.visible = showV1;
    if (cathMesh) cathMesh.visible = showV1;
    if (cathRim) cathRim.visible = showV1;

    if (v2ElecMesh) {
      v2ElecMesh.visible = showV2;
      v2ElecMesh.material.opacity = isOverlay ? 0.52 : 0.96;
      v2ElecMesh.material.needsUpdate = true;
    }
    if (v2RimMesh) v2RimMesh.visible = showV2;
    if (v2CathMesh) {
      v2CathMesh.visible = showV2;
      v2CathMesh.material.opacity = isOverlay ? 0.55 : 1.0;
      v2CathMesh.material.needsUpdate = true;
    }
    if (v2CathRim) v2CathRim.visible = showV2;
    if (shiftLineMesh) shiftLineMesh.visible = isOverlay;
  }

  function setRetestVisitMode(mode) {
    retestVisitMode = mode === "v1" || mode === "v2" ? mode : "both";
    applyRetestVisitStyle();
  }

  function applySproutStyle() {
    const activeHighlight = highlightSprouts && Boolean(sproutLineMesh);
    for (const { mesh, baseColor } of nativeFiberEntries) {
      if (activeHighlight) {
        mesh.material.color.set(0x475569);
        mesh.material.opacity = 0.08;
      } else {
        mesh.material.color.copy(baseColor);
        mesh.material.opacity = 0.16;
      }
      mesh.material.needsUpdate = true;
    }
    if (sproutLineMesh) {
      sproutLineMesh.material.opacity = activeHighlight ? 0.62 : 0.18;
      sproutLineMesh.material.needsUpdate = true;
    }
  }

  function setHighlightSprouts(enabled) {
    highlightSprouts = Boolean(enabled);
    applySproutStyle();
  }

  function setFibersVisible(visible) {
    fibersVisible = Boolean(visible);
    for (const mesh of fiberLineMeshes) {
      mesh.visible = fibersVisible;
    }
  }

  function renderFrame() {
    controls.update();
    renderer.render(scene, camera);
  }

  function startRenderLoop(onTick) {
    stopRenderLoop();
    let prevMs = performance.now();
    const frame = (nowMs) => {
      const dtRealSec = Math.min(0.05, Math.max(0, (nowMs - prevMs) * 0.001));
      prevMs = nowMs;
      if (onTick) onTick(dtRealSec);
      renderFrame();
      animHandle = requestAnimationFrame(frame);
    };
    animHandle = requestAnimationFrame(frame);
  }

  function stopRenderLoop() {
    if (animHandle !== null) {
      cancelAnimationFrame(animHandle);
      animHandle = null;
    }
  }

  function dispose() {
    stopRenderLoop();
    clearWorld();
    controls.dispose();
    renderer.dispose();
    if (renderer.domElement.parentElement === containerEl) {
      containerEl.removeChild(renderer.domElement);
    }
  }

  resize();

  return {
    loadScene,
    updateTime,
    updateStimulus,
    setFibersVisible,
    setHighlightSprouts,
    setRetestVisitMode,
    resetCamera,
    resize,
    renderFrame,
    startRenderLoop,
    stopRenderLoop,
    dispose,
  };
}
