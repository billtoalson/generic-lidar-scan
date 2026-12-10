import ARKit
import AVFoundation
import CoreImage
import SwiftUI

/// One continuous, gravity-aligned scan. A fresh AR session owns each recording.
@MainActor
final class GenericCapture: ObservableObject, Identifiable {
  let id = UUID()
  let session = ARSession()
  let engine = CoverageEngine()
  lazy var renderer = ScanView(session: session, engine: engine)
  let bundle: ScanBundle
  lazy var depth = DepthRecorder(bundle: bundle)
  @Published var message = "Sweep slowly across the surface from a few angles."
  @Published var signal = "Starting LiDAR…"
  private var targetFrame: TargetDepth?
  @Published var saving = false
  @Published var photoCount = 0
  @Published var focus: SIMD3<Float>?
  private let ci = CIContext()
  private var photos: [PhotoRecord] = []
  private var coveragePhotos: [CoverageEngine.Photo] = []
  private var lastPhoto: simd_float4x4?
  private var lastTime = -Double.infinity
  private var recording = false
  private var timer: Timer?
  nonisolated static let radius: Float = 0.35
  static var library: URL { URL.documentsDirectory.appendingPathComponent("Scans") }

  init() throws {
    bundle = ScanBundle(url: FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString))
    for folder in ["photos", "depth"] {
      try FileManager.default.createDirectory(at: bundle.file(folder), withIntermediateDirectories: true)
    }
  }

  func start() {
    guard !recording else { return }
    recording = true
    renderer.onSessionFailure = { [weak self] details in
      self?.message = details.first?.description ?? "Camera tracking failed. Save available data or start another scan."
    }
    let config = ARWorldTrackingConfiguration()
    config.sceneReconstruction = .mesh
    if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
      config.frameSemantics.insert(.sceneDepth)
    }
    session.run(config)
    timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
      Task { @MainActor in self?.sample(manual: false) }
    }
  }

  func sample(manual: Bool) {
    guard recording, !saving, let frame = session.currentFrame else { return }
    guard case .normal = frame.camera.trackingState else {
      signal = "Tracking is settling. Include the edge of the console in view."
      if manual { message = "Move slowly until camera tracking settles, then take the photo." }
      return
    }
    let reading = TargetDepth(frame: frame)
    if let reading, let target = reading.target {
      let distance = simd_distance(target, simd_make_float3(frame.camera.transform.columns.3))
      signal = "Surface at crosshair · " + String(Int((distance * 100).rounded())) + " cm"
      if let focus, simd_distance(focus, target) < Self.radius / 2 { targetFrame = reading }
    } else {
      signal = "No clear depth at the crosshair. Pull back slightly or change the angle."
    }
    depth.consider(frame, room: 0, camera: nil)
    let camera = frame.camera, pose = camera.transform
    if !manual, let lastPhoto {
      guard frame.timestamp - lastTime >= 1,
            simd_distance(pose.columns.3, lastPhoto.columns.3) > 0.06 ||
            simd_dot(pose.columns.2, lastPhoto.columns.2) < 0.985 else { return }
    }
    let k = camera.intrinsics, size = camera.imageResolution
    let record = PhotoRecord(file: String(format: "photos/%05d.jpg", photos.count),
                             room: 0, timestamp: frame.timestamp, width: Int(size.width), height: Int(size.height),
                             transform: pose.columnMajor, intrinsics: k.columnMajor, tracking: "normal", manual: manual)
    do {
      try ci.writeJPEGRepresentation(of: CIImage(cvPixelBuffer: frame.capturedImage), to: bundle.file(record.file),
                                     colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
      photos.append(record)
      photoCount = photos.count
      lastPhoto = pose
      lastTime = frame.timestamp
      let coverage = CoverageEngine.Photo(worldToCamera: pose.inverse, position: simd_make_float3(pose.columns.3),
                       fx: k.columns.0.x, fy: k.columns.1.y, cx: k.columns.2.x, cy: k.columns.2.y,
                       width: Float(size.width), height: Float(size.height), sharpness: 1,
                       depth: DepthRecorder.grid(for: frame), room: 0)
      coveragePhotos.append(coverage)
      engine.add(coverage)
    } catch { message = error.localizedDescription }
  }

  func markCenter() {
    let view = renderer.view
    let point = CGPoint(x: view.bounds.midX, y: view.bounds.midY)
    targetFrame = nil
    if let frame = session.currentFrame, case .normal = frame.camera.trackingState,
       let reading = TargetDepth(frame: frame), let point = reading.target {
      focus = point
      targetFrame = reading
      message = "Area marked. Sweep slowly over the tray and its edges."
      return
    }
    guard let hit = view.hitTest(point, options: [SCNHitTestOption.backFaceCulling: false]).first else {
      message = "Aim at the tray where a surface distance appears, then tap Focus on Area."
      return
    }
    focus = SIMD3(hit.worldCoordinates.x, hit.worldCoordinates.y, hit.worldCoordinates.z)
    message = "The saved mesh will cover 35 cm around this point. Sweep across the edges."
  }

  func save() async throws -> URL {
    guard !saving else { throw CancellationError() }
    saving = true
    defer { saving = false }
    let anchors = session.currentFrame?.anchors.compactMap { $0 as? ARMeshAnchor } ?? []
    let center = focus, destination = bundle.file("mesh.ply")
    // Use the current anchor set, including recent refinements. An optional crop affects
    // only the mesh. Photos and depth samples keep their original camera coordinates.
    let exporter = CoverageEngine()
    exporter.add(contentsOf: coveragePhotos)
    let fallback = center == nil ? session.currentFrame.flatMap(TargetDepth.init(frame:)) : targetFrame
    try await depth.flush()
    let records = depth.records, bundle = self.bundle
    let referencePhotos = photos
    let (counts, fusedViews, outlineViews) = try await Task.detached(priority: .userInitiated) {
      var hasMesh = false
      var fusedViews = 0, outlineViews = 0
      if let center {
        // Bound peak memory and sample across the entire sweep on long recordings.
        let count = min(48, records.count)
        let frames = (0..<count).compactMap { i in
          TargetDepth(record: records[i*(records.count-1)/max(1, count-1)], bundle: bundle)
        }
        if let fused = TargetDepth.fused(frames, center: center, radius: Self.radius) {
          let surface = fused.frame.snapshot().cropped(around: center, radius: Self.radius)
          if !surface.faces.isEmpty {
            let trimmed = PhotoOutline.trim(surface, center: center, photos: referencePhotos, bundle: bundle)
            exporter.update(snapshot: trimmed?.mesh ?? surface)
            outlineViews = trimmed?.views ?? 0
            fusedViews = fused.views
            hasMesh = true
          }
        }
      }
      for anchor in anchors where fusedViews == 0 {
        let snapshot = anchor.snapshot()
        let selected = center.map { snapshot.cropped(around: $0, radius: Self.radius) } ?? snapshot
        if !selected.faces.isEmpty {
          hasMesh = true
          exporter.update(snapshot: selected)
        }
      }
      if !hasMesh, let fallback {
        let surface = fallback.snapshot()
        let selected = center.map { surface.cropped(around: $0, radius: Self.radius) } ?? surface
        if !selected.faces.isEmpty { exporter.update(snapshot: selected) }
      }
      let counts = try await withCheckedThrowingContinuation { continuation in
        exporter.exportPLY(to: destination) { continuation.resume(with: $0) }
      }
      return (counts, fusedViews, outlineViews)
    }.value
    guard counts.faces > 0 else { throw ScanIssue("No mesh in this area yet. Sweep slowly from another angle and try saving again.") }
    try bundle.savePhotos(photos)
    let summary = ScanSummary(vertices: counts.vertices, triangles: counts.faces, photos: photos.count,
                              depthFrames: depth.records.count, centerMeters: center.map { [$0.x, $0.y, $0.z] },
                              radiusMeters: center == nil ? nil : Self.radius, fusedDepthViews: fusedViews, outlinePhotoViews: outlineViews)
    try JSONEncoder().encode(summary).write(to: bundle.file("scan.json"), options: .atomic)
    try FileManager.default.createDirectory(at: Self.library, withIntermediateDirectories: true)
    let saved = Self.library.appendingPathComponent(id.uuidString)
    try FileManager.default.moveItem(at: bundle.url, to: saved)
    stop()
    return saved
  }

  func stop() {
    recording = false
    timer?.invalidate()
    timer = nil
    session.pause()
  }

  func discard() async {
    stop()
    try? await depth.flush()
    try? FileManager.default.removeItem(at: bundle.url)
  }
}

struct ScanIssue: LocalizedError {
  let message: String
  init(_ message: String) { self.message = message }
  var errorDescription: String? { message }
}

struct ScanSummary: Codable {
  var date = Date()
  var units = "meters"
  var vertices, triangles, photos, depthFrames: Int
  var centerMeters: [Float]?
  var radiusMeters: Float?
  var fusedDepthViews: Int?
  var outlinePhotoViews: Int?
}

extension ARMeshAnchor.Snapshot {
  func cropped(around center: SIMD3<Float>, radius: Float) -> Self {
    var result = Self(id: id, transform: transform, positions: [], normals: [], faces: [], classes: [])
    let local = simd_make_float3(transform.inverse * SIMD4(center, 1))
    let inside = positions.map { simd_distance_squared($0, local) <= radius * radius }
    var mapped: [UInt32: UInt32] = [:]
    for triangle in 0..<(faces.count / 3) {
      let corners = faces[(triangle * 3)..<(triangle * 3 + 3)]
      guard corners.allSatisfy({ inside[Int($0)] }) else { continue }
      for corner in corners {
        if let index = mapped[corner] { result.faces.append(index); continue }
        let index = UInt32(result.positions.count)
        mapped[corner] = index
        result.positions.append(positions[Int(corner)])
        result.normals.append(normals[Int(corner)])
        result.faces.append(index)
      }
      if triangle < classes.count { result.classes.append(classes[triangle]) }
    }
    return result
  }
}
