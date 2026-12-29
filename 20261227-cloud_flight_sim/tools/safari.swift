// Opens a page in the engine of Safari with WebGPU turned on, prints what it logs, and takes a picture.
//
//   swift tools/safari.swift http://localhost:5180/mobile.html [seconds] [picture.png] [852x393]
//
// EVAL is run in the page once it says "Tap", or after half of the time, and its result printed.
import WebKit

setvbuf(stdout, nil, _IOLBF, 0)
var arguments = CommandLine.arguments.dropFirst().makeIterator()
let address = arguments.next() ?? "http://localhost:5180/mobile.html"
let seconds = Double(arguments.next() ?? "") ?? 8
let picture = arguments.next() ?? "shots/safari.png"
let size = (arguments.next() ?? "852x393").split(separator: "x").compactMap { Double($0) }

final class Log: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
  func userContentController(_: WKUserContentController, didReceive message: WKScriptMessage) {
    print(message.body)
  }
  func webViewWebContentProcessDidTerminate(_: WKWebView) { print("The page's process ended") }
  func webView(_: WKWebView, didFailProvisionalNavigation _: WKNavigation!, withError error: Error) {
    print(error.localizedDescription)
    exit(1)
  }
}

/// Safari before macOS 26 has WebGPU only as a feature to turn on, for which there is no public function.
func turnOnWebGPU(_ preferences: WKPreferences) {
  let type = WKPreferences.self as AnyObject
  let all = type.perform(Selector(("_features")))?.takeUnretainedValue() as? [NSObject] ?? []
  let set = Selector(("_setEnabled:forFeature:"))
  typealias Set = @convention(c) (AnyObject, Selector, Bool, AnyObject) -> Void
  for feature in all where feature.value(forKey: "key") as? String == "WebGPUEnabled" {
    unsafeBitCast(preferences.method(for: set), to: Set.self)(preferences, set, true, feature)
  }
}

let report = """
  const say = (...all) => webkit.messageHandlers.log.postMessage(
    all.map((x) => (x instanceof Error ? `${x}\\n${x.stack}` : String(x))).join(' '));
  for (const kind of ['error', 'warn', 'log']) console[kind] = (...all) => say(`[${kind}]`, ...all);
  addEventListener('error', (e) => say('[uncaught]', e.message));
  addEventListener('unhandledrejection', (e) => say('[rejected]', e.reason));
  """

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let log = Log()
let configuration = WKWebViewConfiguration()
configuration.websiteDataStore = .nonPersistent()
turnOnWebGPU(configuration.preferences)
let content = configuration.userContentController
content.add(log, name: "log")
content.addUserScript(WKUserScript(source: report, injectionTime: .atDocumentStart, forMainFrameOnly: true))

let frame = NSRect(x: 40, y: 40, width: size[0], height: size[1])
let window = NSWindow(contentRect: frame, styleMask: .titled, backing: .buffered, defer: false)
let view = WKWebView(frame: frame, configuration: configuration)
view.navigationDelegate = log
window.contentView = view
window.orderFrontRegardless()
view.load(URLRequest(url: URL(string: address)!))

if let script = ProcessInfo.processInfo.environment["EVAL"] {
  let wait = "while (!/Tap/.test(document.body?.innerText) && performance.now() < \(seconds * 500))"
    + " await new Promise((r) => setTimeout(r, 100));"
  DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
    view.callAsyncJavaScript(wait + script, in: nil, in: .page) { print($0) }
  }
}
DispatchQueue.main.asyncAfter(deadline: .now() + seconds) {
  view.takeSnapshot(with: nil) { image, _ in
    let bitmap = image?.tiffRepresentation.flatMap(NSBitmapImageRep.init(data:))
    let file = URL(fileURLWithPath: picture)
    try! FileManager.default.createDirectory(
      at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    try! bitmap?.representation(using: .png, properties: [:])?.write(to: file)
    exit(0)
  }
}
app.run()
