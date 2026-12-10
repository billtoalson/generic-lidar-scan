import ARKit

/// Camera-aligned samples from one LiDAR frame. Keep gaps where depth is unreliable.
struct TargetDepth {
  let width: Int, height: Int
  let values: [Float]
  let intrinsics: simd_float3x3
  let pose: simd_float4x4

  init(width: Int, height: Int, values: [Float], intrinsics: simd_float3x3, pose: simd_float4x4) {
    self.width = width
    self.height = height
    self.values = values
    self.intrinsics = intrinsics
    self.pose = pose
  }

  init?(frame: ARFrame) {
    guard let depth = frame.sceneDepth else { return nil }
    let map = depth.depthMap, conf = depth.confidenceMap
    let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
    CVPixelBufferLockBaseAddress(map, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
    if let conf { CVPixelBufferLockBaseAddress(conf, .readOnly) }
    defer { if let conf { CVPixelBufferUnlockBaseAddress(conf, .readOnly) } }
    guard let raw = CVPixelBufferGetBaseAddress(map) else { return nil }
    var samples = [Float](repeating: 0, count: w*h)
    for y in 0..<h {
      let row = raw.advanced(by: y * CVPixelBufferGetBytesPerRow(map)).assumingMemoryBound(to: Float.self)
      let quality = conf.flatMap { CVPixelBufferGetBaseAddress($0)?.advanced(by: y * CVPixelBufferGetBytesPerRow($0)).assumingMemoryBound(to: UInt8.self) }
      for x in 0..<w where (quality?[x] ?? 1) >= 1 { samples[y*w+x] = row[x] }
    }
    var k = frame.camera.intrinsics
    let sx = Float(w) / Float(frame.camera.imageResolution.width)
    let sy = Float(h) / Float(frame.camera.imageResolution.height)
    k.columns.0.x *= sx; k.columns.2.x *= sx
    k.columns.1.y *= sy; k.columns.2.y *= sy
    self.init(width: w, height: h, values: samples, intrinsics: k, pose: frame.camera.transform)
  }

  init?(record: DepthRecorder.Record, bundle: ScanBundle) {
    let w = record.width, h = record.height, k = record.intrinsics
    guard (1...1024).contains(w), (1...1024).contains(h), record.transform.count == 16, k.count == 9,
          let file = try? Data(contentsOf: bundle.file(record.file)),
          let confidence = try? Data(contentsOf: bundle.file(record.confidence)),
          confidence.count == w*h else { return nil }
    let raw = (try? (file as NSData).decompressed(using: .zlib) as Data) ?? file
    guard raw.count == w*h*2 else { return nil }
    let samples = raw.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
      (0..<w*h).map { i -> Float in
        guard confidence[i] >= 1 else { return 0 }
        return Float(bytes.loadUnaligned(fromByteOffset: i*2, as: Float16.self))
      }
    }
    self.init(width: w, height: h, values: samples,
              intrinsics: simd_float3x3([k[0],0,0], [0,k[4],0], [k[6],k[7],1]),
              pose: simd_float4x4(columnMajor: record.transform))
  }

  func point(x: Int, y: Int) -> SIMD3<Float>? {
    let z = values[y*width+x]
    guard z.isFinite, z > 0 else { return nil }
    return SIMD3((Float(x)-intrinsics.columns.2.x)*z/intrinsics.columns.0.x,
                 (intrinsics.columns.2.y-Float(y))*z/intrinsics.columns.1.y, -z)
  }

  var target: SIMD3<Float>? {
    point(x: width/2, y: height/2).map { simd_make_float3(pose * SIMD4($0, 1)) }
  }

  func snapshot() -> ARMeshAnchor.Snapshot {
    var mesh = ARMeshAnchor.Snapshot(id: UUID(), transform: pose, positions: [], normals: [], faces: [], classes: [])
    let step = 2, cols = (width+1)/step
    var grid = [Int](repeating: -1, count: cols*((height+1)/step))
    func triangle(_ a: Int, _ b: Int, _ c: Int) {
      guard a >= 0, b >= 0, c >= 0 else { return }
      let p = mesh.positions[a], q = mesh.positions[b], r = mesh.positions[c]
      let limit = max(0.012, -p.z * 0.05)
      guard simd_distance(p,q) < limit, simd_distance(q,r) < limit, simd_distance(r,p) < limit else { return }
      let normal = simd_cross(q-p,r-p)
      for i in [a,b,c] { mesh.faces.append(UInt32(i)); mesh.normals[i] += normal }
    }
    for y in stride(from: 0, to: height, by: step) {
      for x in stride(from: 0, to: width, by: step) {
        let i = (y/step)*cols + x/step
        if let p = point(x: x,y: y) {
          grid[i] = mesh.positions.count
          mesh.positions.append(p)
          mesh.normals.append(.zero)
        }
        if x > 0, y > 0 {
          triangle(grid[i-cols-1],grid[i-1],grid[i-cols])
          triangle(grid[i-cols],grid[i-1],grid[i])
        }
      }
    }
    // Keep isolated returns out of the bounds used to frame the saved preview.
    var mapped = [UInt32: UInt32]()
    var compact = ARMeshAnchor.Snapshot(id: mesh.id, transform: pose, positions: [], normals: [], faces: [], classes: [])
    for corner in mesh.faces {
      if let index = mapped[corner] {
        compact.faces.append(index)
      } else {
        let index = UInt32(compact.positions.count)
        mapped[corner] = index
        compact.positions.append(mesh.positions[Int(corner)])
        compact.normals.append(mesh.normals[Int(corner)])
        compact.faces.append(index)
      }
    }
    return compact
  }
}
