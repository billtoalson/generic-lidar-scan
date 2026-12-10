import Foundation
import simd

extension TargetDepth {
  /// Use an actual view of the mark as the reconstruction grid. Reproject each other
  /// frame into that view, retaining one visible depth per frame and pixel.
  static func fused(_ frames: [TargetDepth], center: SIMD3<Float>, radius: Float) -> (frame: TargetDepth, views: Int)? {
    func score(_ frame: TargetDepth) -> Float {
      let p = simd_make_float3(frame.pose.inverse * SIMD4(center, 1))
      guard p.z < -0.05 else { return -.infinity }
      let k = frame.intrinsics
      let x = k.columns.2.x + k.columns.0.x * p.x / -p.z
      let y = k.columns.2.y - k.columns.1.y * p.y / -p.z
      guard x >= 0, y >= 0, x < Float(frame.width), y < Float(frame.height),
            let measured = frame.point(x: Int(x), y: Int(y)), abs(measured.z-p.z) < 0.04 else { return -.infinity }
      return -abs(-p.z - 0.42) - hypot(p.x, p.y)
    }
    guard let reference = frames.map({ ($0, score($0)) }).max(by: { $0.1 < $1.1 }),
          reference.1.isFinite else { return nil }
    let ref = reference.0, toRef = ref.pose.inverse, k = ref.intrinsics
    let localCenter = simd_make_float3(toRef * SIMD4(center, 1))
    let count = ref.width * ref.height
    var samples = [[Float]](repeating: [], count: count)
    var views = 0
    for frame in frames {
      let transform = toRef * frame.pose
      var nearest = [Float](repeating: .infinity, count: count)
      for y in 0..<frame.height {
        for x in 0..<frame.width {
          guard let source = frame.point(x: x, y: y) else { continue }
          let p = simd_make_float3(transform * SIMD4(source, 1)), z = -p.z
          guard z > 0.01, simd_distance_squared(p, localCenter) <= radius*radius else { continue }
          let u = (k.columns.2.x + k.columns.0.x*p.x/z).rounded()
          let v = (k.columns.2.y - k.columns.1.y*p.y/z).rounded()
          guard u >= 0, v >= 0, u < Float(ref.width), v < Float(ref.height) else { continue }
          let i = Int(v)*ref.width + Int(u)
          // Anchor the surface to a real observation; avoid mixing foreground and background.
          let observed = ref.values[i]
          guard observed > 0, observed.isFinite, abs(z-observed) <= max(0.012, observed*0.035) else { continue }
          nearest[i] = min(nearest[i], z)
        }
      }
      var contributed = false
      for i in nearest.indices where nearest[i].isFinite {
        samples[i].append(nearest[i])
        contributed = true
      }
      if contributed { views += 1 }
    }
    guard views >= 2 else { return nil }
    var values = [Float](repeating: 0, count: count)
    for i in samples.indices where samples[i].count >= 2 {
      samples[i].sort()
      let mid = samples[i].count / 2
      values[i] = (samples[i][mid] + samples[i][(samples[i].count-1)/2]) / 2
    }
    return (TargetDepth(width: ref.width, height: ref.height, values: values, intrinsics: k, pose: ref.pose), views)
  }
}
