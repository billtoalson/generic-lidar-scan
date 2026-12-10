import ARKit
import XCTest
@testable import HouseCapture

final class GenericScanTests: XCTestCase {
  func testDepthFocusAndMeshWithoutAnAnchor() {
    var pose = matrix_identity_float4x4
    pose.columns.3 = [1, 0, 0, 1]
    let lens = simd_float3x3(columns: ([100,0,0], [0,100,0], [2,2,1]))
    var samples = Array(repeating: Float(0.4), count: 25)
    samples[0] = .nan
    samples[24] = 1.5
    let frame = TargetDepth(width: 5, height: 5, values: samples, intrinsics: lens, pose: pose)
    XCTAssertEqual(frame.target, SIMD3(1,0,-0.4))
    let surface = frame.snapshot()
    XCTAssertEqual(surface.faces.count / 3, 6)
    XCTAssertTrue(surface.faces.allSatisfy { surface.positions[Int($0)].z == -0.4 })
  }

  func testFocusedAndFullMeshesExportWithoutRoomLayout() async throws {
    let points: [SIMD3<Float>] = [[0,0,0], [0.2,0,0], [0,0.1,0], [0.7,0,0]]
    var transform = matrix_identity_float4x4
    transform.columns.3 = [1,2,3,1]
    let full = ARMeshAnchor.Snapshot(id: UUID(), transform: transform, positions: points,
      normals: Array(repeating: [0,0,1], count: 4), faces: [0,1,2,1,2,3], classes: [0,0])
    let focused = full.cropped(around: [1,2,3], radius: 0.35)
    XCTAssertEqual(focused.positions, Array(points.prefix(3)))
    XCTAssertTrue(full.cropped(around: [0,0,0], radius: 0.35).faces.isEmpty)
    for (snapshot, count) in [(focused, 1), (full, 2)] {
      let engine = CoverageEngine()
      let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      defer { try? FileManager.default.removeItem(at: folder) }
      let url = folder.appendingPathComponent("mesh.ply")
      engine.update(snapshot: snapshot)
      let stats = try await withCheckedThrowingContinuation { c in engine.exportPLY(to: url) { c.resume(with: $0) } }
      XCTAssertEqual(stats.faces, count)
      let mesh = try PLYMesh.load(url: url)
      XCTAssertEqual(mesh.faceCount, count)
      XCTAssertEqual(mesh.position(0), SIMD3(1,2,3))
      XCTAssertEqual(mesh.position(1).x - mesh.position(0).x, 0.2, accuracy: 0.00001)
      let zip = try FolderZipper.zip(folder, name: "test")
      defer { FolderZipper.removeArchive(zip) }
      XCTAssertEqual(try Data(contentsOf: zip).prefix(2), Data("PK".utf8))
    }
  }
}
