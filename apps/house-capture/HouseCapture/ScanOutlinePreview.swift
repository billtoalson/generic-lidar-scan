import SceneKit
import UIKit
import ImageIO

/// Edges belonging to exactly one retained triangle form the boundary of the saved surface.
struct ScanOutlinePreview {
  struct Edge: Hashable {
    let a: UInt32, b: UInt32
    init(_ first: UInt32, _ second: UInt32) {
      a = min(first, second)
      b = max(first, second)
    }
  }

  let edges: [Edge]
  init(indices: [UInt32]) {
    var counts: [Edge: Int] = [:]
    for t in 0..<(indices.count/3) {
      let i = t*3
      let a = indices[i], b = indices[i+1], c = indices[i+2]
      for edge in [Edge(a,b), Edge(b,c), Edge(c,a)] { counts[edge, default: 0] += 1 }
    }
    edges = counts.compactMap { $0.value == 1 ? $0.key : nil }
  }

  private static let green = UIColor(red: 0.05, green: 0.96, blue: 0.50, alpha: 1)

  func node(mesh: PLYMesh) -> SCNNode {
    let root = SCNNode()
    let material = SCNMaterial()
    material.lightingModel = .constant
    material.diffuse.contents = Self.green
    material.isDoubleSided = true
    let up = SIMD3<Float>(0,1,0)
    let radius = CGFloat(simd_length(mesh.boundsMax-mesh.boundsMin))*0.003
    for edge in edges {
      let a = mesh.position(Int(edge.a)), b = mesh.position(Int(edge.b))
      let length = simd_distance(a,b)
      guard length > 0 else { continue }
      let tube = SCNCylinder(radius: radius, height: CGFloat(length)+radius)
      tube.radialSegmentCount = 6
      tube.materials = [material]
      let node = SCNNode(geometry: tube)
      node.simdPosition = (a+b)/2
      node.simdOrientation = simd_quatf(from: up, to: (b-a)/length)
      root.addChildNode(node)
    }
    return root.flattenedClone()
  }

  func photo(mesh: PLYMesh, bundle: ScanBundle) -> UIImage? {
    guard !edges.isEmpty else { return nil }
    // Prefer an image that frames the complete outline with a little desk visible.
    var best: (score: Float, photo: PhotoRecord, points: [SIMD2<Float>])?
    let ids = Set(edges.flatMap { [$0.a,$0.b] }).sorted()
    for photo in bundle.photos {
      guard photo.transform.count == 16, photo.intrinsics.count == 9, photo.width > 0, photo.height > 0 else { continue }
      let view = simd_float4x4(columnMajor: photo.transform).inverse
      let k = photo.intrinsics
      var points = [SIMD2<Float>](), inside = 0
      var lo = SIMD2<Float>(repeating: .infinity), hi = -lo
      for id in ids {
        let p = view * SIMD4(mesh.position(Int(id)),1)
        guard p.z < -0.01 else { break }
        let uv = SIMD2((k[6]-k[0]*p.x/p.z)/Float(photo.width), (k[7]+k[4]*p.y/p.z)/Float(photo.height))
        points.append(uv)
        lo = simd_min(lo,uv); hi = simd_max(hi,uv)
        if uv.x > 0.015, uv.y > 0.015, uv.x < 0.985, uv.y < 0.985 { inside += 1 }
      }
      guard points.count == ids.count else { continue }
      let coverage = Float(inside)/Float(ids.count)
      let area = (hi.x-lo.x)*(hi.y-lo.y)
      let score = coverage*4 - abs(area-0.55)
      if coverage > 0.65, best == nil || score > best!.score { best = (score,photo,points) }
    }
    guard let best, let src = CGImageSourceCreateWithURL(bundle.file(best.photo.file) as CFURL,nil),
          let cg = CGImageSourceCreateThumbnailAtIndex(src,0,[
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 1400
          ] as CFDictionary) else { return nil }
    let size = CGSize(width: cg.width,height: cg.height)
    let lookup = Dictionary(uniqueKeysWithValues: zip(ids,best.points))
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    return UIGraphicsImageRenderer(size: size,format: format).image { context in
      UIImage(cgImage: cg).draw(in: CGRect(origin: .zero,size: size))
      let path = CGMutablePath()
      for edge in edges {
        guard let a = lookup[edge.a], let b = lookup[edge.b] else { continue }
        path.move(to: CGPoint(x: CGFloat(a.x)*size.width,y: CGFloat(a.y)*size.height))
        path.addLine(to: CGPoint(x: CGFloat(b.x)*size.width,y: CGFloat(b.y)*size.height))
      }
      let ctx = context.cgContext
      ctx.setLineCap(.round)
      for (color,width) in [(UIColor.black.withAlphaComponent(0.8),8.0),(Self.green,4.5)] {
        ctx.addPath(path); ctx.setStrokeColor(color.cgColor); ctx.setLineWidth(width); ctx.strokePath()
      }
    }
  }
}
