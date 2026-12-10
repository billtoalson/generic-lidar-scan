import ARKit
import ImageIO

/// Segment the connected tonal region containing the user's mark in each camera view.
struct OutlineView {
  let mask: [Bool]
  let width: Int, height: Int
  let camera: simd_float4x4
  let fx: Float, fy: Float, cx: Float, cy: Float

  func pixel(_ point: SIMD3<Float>) -> Int? {
    let p = camera * SIMD4(point, 1)
    guard p.z < -0.03 else { return nil }
    let x = (cx - fx*p.x/p.z).rounded(), y = (cy + fy*p.y/p.z).rounded()
    guard x >= 0, y >= 0, x < Float(width), y < Float(height) else { return nil }
    return Int(y)*width + Int(x)
  }

  init?(photo: PhotoRecord, bundle: ScanBundle, center: SIMD3<Float>) {
    guard photo.intrinsics.count == 9, photo.transform.count == 16,
          let src = CGImageSourceCreateWithURL(bundle.file(photo.file) as CFURL, nil),
          let image = CGImageSourceCreateThumbnailAtIndex(src, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 384
          ] as CFDictionary) else { return nil }
    let w = image.width, h = image.height
    var gray = [UInt8](repeating: 0, count: w*h)
    let drawn = gray.withUnsafeMutableBytes { bytes -> Bool in
      guard let context = CGContext(data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8,
        bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
      context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
      return true
    }
    guard drawn else { return nil }
    width = w; height = h
    camera = simd_float4x4(columnMajor: photo.transform).inverse
    let k = photo.intrinsics, sx = Float(w)/Float(photo.width), sy = Float(h)/Float(photo.height)
    fx = k[0]*sx; fy = k[4]*sy; cx = k[6]*sx; cy = k[7]*sy
    let p = camera * SIMD4(center, 1)
    guard p.z < -0.03 else { return nil }
    let x = (cx - fx*p.x/p.z).rounded(), y = (cy + fy*p.y/p.z).rounded()
    guard x >= 1, y >= 1, x < Float(w-1), y < Float(h-1),
          let selected = Self.segment(gray, w, h, seed: Int(y)*w+Int(x)) else { return nil }
    mask = selected
  }

  // Otsu separation plus a seed-connected component excludes other objects of the same tone.
  static func segment(_ pixels: [UInt8], _ w: Int, _ h: Int, seed: Int) -> [Bool]? {
    var hist = [Int](repeating: 0, count: 256)
    for value in pixels { hist[Int(value)] += 1 }
    let total = pixels.count
    let sum = hist.enumerated().reduce(0) { $0 + $1.offset*$1.element }
    var count = 0, partial = 0, threshold = 0, best = 0.0, separation = 0.0
    for i in 0..<255 {
      count += hist[i]; partial += i*hist[i]
      guard count > 0, count < total else { continue }
      let gap = Double(sum-partial)/Double(total-count) - Double(partial)/Double(count)
      let score = Double(count)*Double(total-count)*gap*gap
      if score > best { best = score; threshold = i; separation = gap }
    }
    guard separation >= 35 else { return nil }
    let dark = pixels[seed] <= threshold
    // Pull the dividing level toward the selected tone to reduce penumbra on the support.
    let shift = min(Int(separation/8), abs(Int(pixels[seed])-threshold)/2)
    threshold += dark ? -shift : shift
    var region = [Bool](repeating: false, count: total), queue = [seed], head = 0
    region[seed] = true
    func visit(_ i: Int) {
      if !region[i], (pixels[i] <= threshold) == dark { region[i] = true; queue.append(i) }
    }
    while head < queue.count {
      let i = queue[head]; head += 1
      if i%w > 0 { visit(i-1) }
      if i%w < w-1 { visit(i+1) }
      if i >= w { visit(i-w) }
      if i+w < total { visit(i+w) }
    }
    guard queue.count >= total/100, queue.count < total*9/10 else { return nil }
    return region
  }
}

enum PhotoOutline {
  /// Every retained vertex keeps its original LiDAR position and normal.
  static func trim(_ mesh: ARMeshAnchor.Snapshot, center: SIMD3<Float>, photos: [PhotoRecord],
                   bundle: ScanBundle) -> (mesh: ARMeshAnchor.Snapshot, views: Int)? {
    let count = min(48, photos.count)
    let views = (0..<count).compactMap { i in
      OutlineView(photo: photos[i*(photos.count-1)/max(1,count-1)], bundle: bundle, center: center)
    }
    guard views.count >= 2 else { return nil }
    let normalSum = mesh.normals.reduce(SIMD3<Float>.zero, +)
    guard simd_length_squared(normalSum) > 0 else { return nil }
    let normal = simd_normalize(simd_make_float3(mesh.transform * SIMD4(normalSum, 0)))
    let weights = views.map { view in
      let axis = simd_make_float3(view.camera.inverse.columns.2)
      let cosine = max(0, simd_dot(normal, axis))
      return cosine*cosine
    }
    let keep = mesh.positions.map { local in
      let p = simd_make_float3(mesh.transform * SIMD4(local, 1))
      var yes = 0, totalWeight: Float = 0, yesWeight: Float = 0
      for (i, view) in views.enumerated() {
        guard weights[i] > 0.1, let pixel = view.pixel(p) else { continue }
        totalWeight += weights[i]
        if view.mask[pixel] { yes += 1; yesWeight += weights[i] }
      }
      return yes >= 2 && yesWeight >= totalWeight*0.68
    }
    var result = ARMeshAnchor.Snapshot(id: mesh.id, transform: mesh.transform, positions: [], normals: [], faces: [], classes: [])
    var map = [Int](repeating: -1, count: keep.count)
    for face in 0..<(mesh.faces.count/3) {
      let corners = mesh.faces[(face*3)..<(face*3+3)]
      guard corners.allSatisfy({ keep[Int($0)] }) else { continue }
      for corner in corners {
        let i = Int(corner)
        if map[i] < 0 {
          map[i] = result.positions.count
          result.positions.append(mesh.positions[i]); result.normals.append(mesh.normals[i])
        }
        result.faces.append(UInt32(map[i]))
      }
      if face < mesh.classes.count { result.classes.append(mesh.classes[face]) }
    }
    guard result.faces.count >= max(12,mesh.faces.count/100), result.faces.count < mesh.faces.count else { return nil }
    return (result, weights.filter { $0 > 0.1 }.count)
  }
}
