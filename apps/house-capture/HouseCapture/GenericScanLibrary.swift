import ARKit
import AVFoundation
import SceneKit
import SwiftUI

struct GenericScanLibrary: View {
  @State private var scans: [URL] = []
  @State private var capture: GenericCapture?
  @State private var error: String?
  @State private var opening = false
  @State private var path: [URL] = []

  var body: some View {
    NavigationStack(path: $path) {
      List {
        Button {
          opening = true
          Task {
            defer { opening = false }
            guard await AVCaptureDevice.requestAccess(for: .video) else {
              error = "Allow camera access for Generic Scan in Settings."
              return
            }
            do { capture = try GenericCapture() } catch { self.error = error.localizedDescription }
          }
        } label: {
          Label("New Scan", systemImage: "viewfinder")
        }.disabled(opening || !ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh))
        if !ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
          Text("Use a LiDAR-equipped iPhone or iPad to capture a scan.")
        }
        Section("Saved scans") {
          if scans.isEmpty { Text("Scans you save will appear here.").foregroundStyle(.secondary) }
          ForEach(scans, id: \.self) { url in
            NavigationLink(value: url) { Text(scanTitle(url)) }
          }
        }
      }
      .navigationTitle("Generic Scan")
      .navigationDestination(for: URL.self) { GenericScanDetail(folder: $0) }
      .onAppear(perform: reload)
      .fullScreenCover(item: $capture) { active in
        GenericRecording(capture: active) { result in
          capture = nil
          reload()
          if let result { path = [result] }
        }
      }
      .alert("Cannot open scanner", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
        Button("OK") {}
      } message: { Text(error ?? "") }
    }
  }

  private func reload() {
    let root = GenericCapture.library
    guard FileManager.default.fileExists(atPath: root.path) else { scans = []; return }
    do {
      scans = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.creationDateKey])
        .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("scan.json").path) }
        .sorted { scanDate($0) > scanDate($1) }
    } catch { self.error = error.localizedDescription }
  }
}

private func scanDate(_ url: URL) -> Date {
  (try? url.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
}

private func scanTitle(_ url: URL) -> String {
  scanDate(url).formatted(date: .abbreviated, time: .standard)
}

private struct GenericCameraView: UIViewRepresentable {
  let capture: GenericCapture
  func makeUIView(context: Context) -> ARSCNView { capture.renderer.view }
  func updateUIView(_ view: ARSCNView, context: Context) {}
}

private struct GenericRecording: View {
  @ObservedObject var capture: GenericCapture
  let close: (URL?) -> Void
  @State private var confirmDiscard = false
  var body: some View {
    ZStack {
      GenericCameraView(capture: capture)
      Image(systemName: "plus").foregroundStyle(.white).shadow(radius: 2).allowsHitTesting(false)
    }
    .safeAreaInset(edge: .top) {
      HStack {
        Button("Cancel") { confirmDiscard = true }
        Spacer()
        Label("\(capture.photoCount)", systemImage: "photo")
        Spacer()
        Button(capture.saving ? "Saving…" : "Save Scan") {
          Task {
            do { close(try await capture.save()) }
            catch { capture.message = error.localizedDescription }
          }
        }.bold()
      }.disabled(capture.saving).padding().background(.regularMaterial)
    }
    .safeAreaInset(edge: .bottom) {
      VStack {
        Text(capture.signal).font(.headline)
        Text(capture.message).font(.callout)
        HStack {
          Button(capture.focus == nil ? "Focus on Area" : "Use Full Scene") {
            if capture.focus == nil { capture.markCenter() }
            else { capture.focus = nil; capture.message = "Saving the full visible mesh." }
          }
          Button("Take Photo") { capture.sample(manual: true) }
        }.buttonStyle(.bordered)
      }.disabled(capture.saving).padding().frame(maxWidth: .infinity).background(.regularMaterial)
    }
    .interactiveDismissDisabled()
    .confirmationDialog("Discard this scan?", isPresented: $confirmDiscard) {
      Button("Discard Scan", role: .destructive) { Task { await capture.discard(); close(nil) } }
    }
    .onAppear { capture.start() }
    .onDisappear { capture.stop() }
  }
}

private struct GenericScanDetail: View {
  let folder: URL
  @State private var outlinePhoto: UIImage?
  @State private var showPhoto = true
  @State private var scene: SCNScene?
  @State private var summary: ScanSummary?
  @State private var issue: String?
  @State private var archive: URL?
  @State private var sharing = false
  var body: some View {
    VStack {
      if outlinePhoto != nil {
        Picker("Preview", selection: $showPhoto) {
          Text("Photo outline").tag(true)
          Text("3D surface").tag(false)
        }.pickerStyle(.segmented).padding(.horizontal)
      }
      if showPhoto, let outlinePhoto {
        Image(uiImage: outlinePhoto).resizable().scaledToFit()
          .frame(maxWidth: .infinity, maxHeight: .infinity)
          .accessibilityLabel("Green outline of the saved surface over a capture photo")
      } else if let scene {
        SceneView(scene: scene, options: [.allowsCameraControl, .autoenablesDefaultLighting])
      } else if issue == nil { ProgressView() }
      if let issue { Text(issue).foregroundStyle(.secondary) }
      if let summary {
        if let photos = summary.outlinePhotoViews, photos > 0 { Text("Outline from \(photos) photos").font(.caption) }
        if let views = summary.fusedDepthViews, views > 0 { Text("Surface from \(views) depth views").font(.caption) }
        Text("\(summary.triangles) triangles · \(summary.photos) photos · \(summary.depthFrames) depth frames")
          .font(.footnote)
      }
      Button(sharing ? "Preparing…" : "Share Scan ZIP") {
        sharing = true
        Task {
          defer { sharing = false }
          do {
            let folder = folder
            archive = try await Task.detached { try FolderZipper.zip(folder, name: "Scan-" + folder.lastPathComponent.prefix(8)) }.value
          } catch { issue = error.localizedDescription }
        }
      }.buttonStyle(.borderedProminent).disabled(sharing)
    }.padding(.bottom)
    .navigationTitle(scanTitle(folder)).navigationBarTitleDisplayMode(.inline)
    .task {
      do {
        summary = try JSONDecoder().decode(ScanSummary.self, from: Data(contentsOf: folder.appendingPathComponent("scan.json")))
        let mesh = try await Task.detached { try PLYMesh.load(url: folder.appendingPathComponent("mesh.ply")) }.value
        let vertices = SCNGeometrySource(data: mesh.positions.withUnsafeBufferPointer { Data(buffer: $0) },
          semantic: .vertex, vectorCount: mesh.vertexCount, usesFloatComponents: true, componentsPerVector: 3,
          bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
        let normals = SCNGeometrySource(data: mesh.normals.withUnsafeBufferPointer { Data(buffer: $0) },
          semantic: .normal, vectorCount: mesh.vertexCount, usesFloatComponents: true, componentsPerVector: 3,
          bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
        let geometry = SCNGeometry(sources: [vertices, normals], elements: [SCNGeometryElement(indices: mesh.indices, primitiveType: .triangles)])
        let material = SCNMaterial()
        material.isDoubleSided = true
        geometry.materials = [material]
        let preview = SCNScene()
        preview.rootNode.addChildNode(SCNNode(geometry: geometry))
        if (summary?.outlinePhotoViews ?? 0) > 0 {
          let outline = ScanOutlinePreview(indices: mesh.indices)
          preview.rootNode.addChildNode(outline.node(mesh: mesh))
          outlinePhoto = await Task.detached {
            outline.photo(mesh: mesh, bundle: ScanBundle(url: folder))
          }.value
        }
        scene = preview
      } catch { issue = error.localizedDescription }
    }
    .sheet(isPresented: Binding(get: { archive != nil }, set: { if !$0 { archive = nil } })) {
      if let archive { ShareSheet(items: [archive]) }
    }
  }
}
