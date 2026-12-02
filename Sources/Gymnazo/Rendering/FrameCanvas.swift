#if canImport(CoreGraphics)
    import CoreGraphics
    import CoreText
    import Foundation

    /// An RGBA color used by the CoreGraphics frame renderers.
    struct FrameColor: Sendable, Equatable {
        var red: CGFloat
        var green: CGFloat
        var blue: CGFloat
        var alpha: CGFloat

        /// Creates a color from 0–255 channel values, matching Gymnasium's pygame colors.
        init(_ red: Int, _ green: Int, _ blue: Int, alpha: CGFloat = 1) {
            self.red = CGFloat(red) / 255
            self.green = CGFloat(green) / 255
            self.blue = CGFloat(blue) / 255
            self.alpha = alpha
        }

        /// Creates a color from 0–1 channel values.
        init(red: CGFloat, green: CGFloat, blue: CGFloat, alpha: CGFloat = 1) {
            self.red = red
            self.green = green
            self.blue = blue
            self.alpha = alpha
        }

        init(white: CGFloat, alpha: CGFloat = 1) {
            self.init(red: white, green: white, blue: white, alpha: alpha)
        }

        func opacity(_ alpha: CGFloat) -> FrameColor {
            FrameColor(red: red, green: green, blue: blue, alpha: self.alpha * alpha)
        }

        var cgColor: CGColor {
            CGColor(srgbRed: red, green: green, blue: blue, alpha: alpha)
        }

        static let white = FrameColor(255, 255, 255)
        static let black = FrameColor(0, 0, 0)
        static let red = FrameColor(255, 59, 48)
        static let green = FrameColor(52, 199, 89)
        static let blue = FrameColor(0, 122, 255)
        static let yellow = FrameColor(255, 204, 0)
        static let orange = FrameColor(255, 149, 0)
        static let cyan = FrameColor(50, 173, 230)
        static let gray = FrameColor(142, 142, 147)
    }

    /// A thin drawing surface over `CGContext` with the primitives the environment
    /// renderers need.
    ///
    /// The canvas is nonisolated, so environments can produce `rgb_array` frames from
    /// any thread. With ``Origin/bottomLeft`` the coordinates match Gymnasium's
    /// classic-control pygame code after its final vertical flip. With
    /// ``Origin/topLeft`` they match SwiftUI's `Canvas`, so a renderer can draw both
    /// an image and a SwiftUI view through `GraphicsContext.withCGContext`.
    struct FrameCanvas {
        enum Origin {
            case bottomLeft
            case topLeft
        }

        let context: CGContext
        let size: CGSize
        let origin: Origin

        /// Wraps an existing context whose coordinate system already matches `origin`.
        init(context: CGContext, size: CGSize, origin: Origin) {
            self.context = context
            self.size = size
            self.origin = origin
        }

        /// Renders an opaque sRGB image of the given pixel size.
        static func image(
            width: Int,
            height: Int,
            origin: Origin,
            background: FrameColor = .white,
            draw: (FrameCanvas) -> Void
        ) -> CGImage? {
            guard width > 0, height > 0,
                let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
                let context = CGContext(
                    data: nil,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width * 4,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                )
            else {
                return nil
            }
            context.setShouldAntialias(true)
            if origin == .topLeft {
                context.translateBy(x: 0, y: CGFloat(height))
                context.scaleBy(x: 1, y: -1)
            }
            let canvas = FrameCanvas(
                context: context,
                size: CGSize(width: width, height: height),
                origin: origin
            )
            canvas.fill(CGRect(origin: .zero, size: canvas.size), background)
            draw(canvas)
            return context.makeImage()
        }

        // MARK: Rectangles

        func fill(_ rect: CGRect, _ color: FrameColor) {
            context.setFillColor(color.cgColor)
            context.fill(rect)
        }

        func stroke(_ rect: CGRect, _ color: FrameColor, width: CGFloat = 1) {
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(width)
            context.stroke(rect)
        }

        func fill(roundedRect rect: CGRect, radius: CGFloat, _ color: FrameColor) {
            context.setFillColor(color.cgColor)
            context.addPath(roundedPath(rect, radius: radius))
            context.fillPath()
        }

        func stroke(
            roundedRect rect: CGRect,
            radius: CGFloat,
            _ color: FrameColor,
            width: CGFloat = 1
        ) {
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(width)
            context.addPath(roundedPath(rect, radius: radius))
            context.strokePath()
        }

        // MARK: Polygons and lines

        func fill(polygon points: [CGPoint], _ color: FrameColor) {
            guard points.count > 2 else { return }
            context.setFillColor(color.cgColor)
            context.addLines(between: points)
            context.closePath()
            context.fillPath()
        }

        func stroke(
            polygon points: [CGPoint],
            _ color: FrameColor,
            width: CGFloat = 1
        ) {
            guard points.count > 1 else { return }
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(width)
            context.addLines(between: points)
            context.closePath()
            context.strokePath()
        }

        func line(
            from start: CGPoint,
            to end: CGPoint,
            _ color: FrameColor,
            width: CGFloat = 1,
            cap: CGLineCap = .butt
        ) {
            polyline([start, end], color, width: width, cap: cap)
        }

        func polyline(
            _ points: [CGPoint],
            _ color: FrameColor,
            width: CGFloat = 1,
            cap: CGLineCap = .butt
        ) {
            guard points.count > 1 else { return }
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(width)
            context.setLineCap(cap)
            context.setLineJoin(.round)
            context.addLines(between: points)
            context.strokePath()
            context.setLineCap(.butt)
        }

        // MARK: Circles

        func fill(circle center: CGPoint, radius: CGFloat, _ color: FrameColor) {
            context.setFillColor(color.cgColor)
            context.fillEllipse(in: circleRect(center, radius))
        }

        func stroke(
            circle center: CGPoint,
            radius: CGFloat,
            _ color: FrameColor,
            width: CGFloat = 1
        ) {
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(width)
            context.strokeEllipse(in: circleRect(center, radius))
        }

        func stroke(
            arcAround center: CGPoint,
            radius: CGFloat,
            from startAngle: CGFloat,
            to endAngle: CGFloat,
            clockwise: Bool,
            _ color: FrameColor,
            width: CGFloat = 1
        ) {
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(width)
            context.setLineCap(.round)
            context.addArc(
                center: center,
                radius: radius,
                startAngle: startAngle,
                endAngle: endAngle,
                clockwise: clockwise
            )
            context.strokePath()
            context.setLineCap(.butt)
        }

        // MARK: Clipping

        func clipped(to rect: CGRect, _ body: () -> Void) {
            context.saveGState()
            context.clip(to: rect)
            body()
            context.restoreGState()
        }

        // MARK: Text

        /// Draws a single line of text centered on `center`.
        func text(
            _ string: String,
            centeredAt center: CGPoint,
            size: CGFloat,
            _ color: FrameColor,
            bold: Bool = false
        ) {
            guard !string.isEmpty else { return }
            let line = makeLine(string, size: size, color: color, bold: bold)
            var ascent: CGFloat = 0
            var descent: CGFloat = 0
            var leading: CGFloat = 0
            let width = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))

            context.saveGState()
            context.textMatrix = .identity
            context.translateBy(x: center.x, y: center.y)
            if origin == .topLeft {
                context.scaleBy(x: 1, y: -1)
            }
            context.textPosition = CGPoint(x: -width / 2, y: -(ascent - descent) / 2)
            CTLineDraw(line, context)
            context.restoreGState()
        }

        // MARK: Helpers

        private func makeLine(
            _ string: String,
            size: CGFloat,
            color: FrameColor,
            bold: Bool
        ) -> CTLine {
            let font =
                CTFontCreateUIFontForLanguage(bold ? .emphasizedSystem : .system, size, nil)
                ?? CTFontCreateWithName("Helvetica" as CFString, size, nil)
            let attributes: [NSAttributedString.Key: Any] = [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): color.cgColor,
            ]
            let attributed = NSAttributedString(string: string, attributes: attributes)
            return CTLineCreateWithAttributedString(attributed)
        }

        private func roundedPath(_ rect: CGRect, radius: CGFloat) -> CGPath {
            let clamped = max(0, min(radius, min(rect.width, rect.height) / 2))
            return CGPath(
                roundedRect: rect,
                cornerWidth: clamped,
                cornerHeight: clamped,
                transform: nil
            )
        }

        private func circleRect(_ center: CGPoint, _ radius: CGFloat) -> CGRect {
            CGRect(
                x: center.x - radius,
                y: center.y - radius,
                width: radius * 2,
                height: radius * 2
            )
        }
    }

    extension CGPoint {
        /// Rotates the point around the origin, matching pygame's `Vector2.rotate_rad`.
        func rotated(by radians: CGFloat) -> CGPoint {
            let c = cos(radians)
            let s = sin(radians)
            return CGPoint(x: x * c - y * s, y: x * s + y * c)
        }

        func offset(_ dx: CGFloat, _ dy: CGFloat) -> CGPoint {
            CGPoint(x: x + dx, y: y + dy)
        }
    }
#endif
