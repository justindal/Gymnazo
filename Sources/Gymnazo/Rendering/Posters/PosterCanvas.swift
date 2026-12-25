#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    /// Draws the environments' live views in a flat poster style.
    ///
    /// These drawings are only for people to watch. `rgb_array` frames and pixel observations have
    /// their own renderers, so changing a poster never changes what an agent trains on.
    enum Poster {
        static let ink = FrameColor(hex: 0x10182F)
        static let red = FrameColor(hex: 0xE5402B)
        static let yellow = FrameColor(hex: 0xFFD84D)
        static let skin = FrameColor(hex: 0xF7C98B)
    }

    extension FrameColor {
        init(hex: UInt32, alpha: CGFloat = 1) {
            self.init(
                red: CGFloat((hex >> 16) & 0xFF) / 255,
                green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255,
                alpha: alpha
            )
        }
    }

    /// Shapes shared by the posters. All of them expect a canvas with a top-left origin.
    extension FrameCanvas {
        func background(_ color: FrameColor) {
            fill(CGRect(origin: .zero, size: size), color)
        }

        func fill(
            ellipse center: CGPoint, _ radiusX: CGFloat, _ radiusY: CGFloat, _ color: FrameColor
        ) {
            context.setFillColor(color.cgColor)
            context.fillEllipse(
                in: CGRect(
                    x: center.x - radiusX, y: center.y - radiusY, width: radiusX * 2,
                    height: radiusY * 2)
            )
        }

        /// Fills a polygon with a gradient from its top to its bottom.
        func fill(polygon points: [CGPoint], from top: FrameColor, to bottom: FrameColor) {
            guard points.count > 2,
                let space = CGColorSpace(name: CGColorSpace.sRGB),
                let gradient = CGGradient(
                    colorsSpace: space,
                    colors: [top.cgColor, bottom.cgColor] as CFArray,
                    locations: nil
                )
            else { return }
            let heights = points.map(\.y)
            context.saveGState()
            context.addLines(between: points)
            context.closePath()
            context.clip()
            context.drawLinearGradient(
                gradient,
                start: CGPoint(x: 0, y: heights.min() ?? 0),
                end: CGPoint(x: 0, y: heights.max() ?? 0),
                options: []
            )
            context.restoreGState()
        }

        /// Draws with `center` as the origin, turned by `angle` clockwise.
        func placed(at center: CGPoint, angle: CGFloat = 0, _ body: () -> Void) {
            context.saveGState()
            context.translateBy(x: center.x, y: center.y)
            context.rotate(by: angle)
            body()
            context.restoreGState()
        }

        func flag(at base: CGPoint, height: CGFloat, _ cloth: FrameColor = Poster.yellow) {
            let top = base.offset(0, -height)
            line(from: base, to: top, .white, width: height * 0.055, cap: .round)
            fill(
                polygon: [
                    top.offset(1, 0), top.offset(height * 0.52, height * 0.17),
                    top.offset(1, height * 0.34),
                ],
                cloth
            )
        }

        func cloud(at center: CGPoint, scale: CGFloat, _ color: FrameColor) {
            context.saveGState()
            context.setAlpha(color.alpha)
            context.beginTransparencyLayer(auxiliaryInfo: nil)
            let solid = FrameColor(red: color.red, green: color.green, blue: color.blue)
            fill(ellipse: center, 34 * scale, 13 * scale, solid)
            fill(ellipse: center.offset(-14 * scale, -9 * scale), 16 * scale, 13 * scale, solid)
            fill(ellipse: center.offset(10 * scale, -12 * scale), 20 * scale, 16 * scale, solid)
            context.endTransparencyLayer()
            context.restoreGState()
        }

        /// The direction a ``person(at:height:shirt:hat:facing:)`` looks.
        enum Facing {
            case left, right, up, down
        }

        /// Draws a small figure centered on `center`.
        func person(
            at center: CGPoint, height: CGFloat, shirt: FrameColor, legs: FrameColor = Poster.ink,
            hat: FrameColor? = nil, facing: Facing = .down
        ) {
            let unit = height / 80
            func at(_ x: CGFloat, _ y: CGFloat) -> CGPoint { center.offset(x * unit, y * unit) }

            for x: CGFloat in [-8, 8] {
                line(from: at(x, 24), to: at(x, 36), legs, width: 9 * unit, cap: .round)
            }
            fill(
                roundedRect: CGRect(
                    origin: at(-18, -10), size: CGSize(width: 36 * unit, height: 37 * unit)),
                radius: 11 * unit,
                shirt
            )
            fill(circle: at(0, -19), radius: 14 * unit, Poster.skin)
            if let hat {
                fill(polygon: [at(-15, -23), at(15, -23), at(4, -42)], hat)
                fill(circle: at(4, -41), radius: 4.5 * unit, .white)
            }
            let eyes: [CGFloat]
            switch facing {
            case .down: eyes = [-4.5, 4.5]
            case .left: eyes = [-9, -2]
            case .right: eyes = [2, 9]
            case .up: eyes = []
            }
            for x in eyes {
                fill(circle: at(x, -17), radius: 2.2 * unit, Poster.ink)
            }
        }

        func score(_ score: Int, top: CGFloat = 14) {
            let text = "\(score)"
            let width = max(34, 18 + CGFloat(text.count) * 10)
            let pill = CGRect(x: 14, y: top, width: width, height: 28)
            fill(roundedRect: pill, radius: 14, Poster.ink.opacity(0.55))
            self.text(
                text, centeredAt: CGPoint(x: pill.midX, y: pill.midY), size: 16, .white, bold: true)
        }
    }
#endif

#if canImport(SwiftUI) && canImport(CoreGraphics)
    import SwiftUI

    /// Shows a poster, stretched from the size it was designed at to the size of the view.
    struct PosterCanvas: View {
        let size: CGSize
        let draw: (FrameCanvas) -> Void

        var body: some View {
            Canvas { context, viewSize in
                context.scaleBy(x: viewSize.width / size.width, y: viewSize.height / size.height)
                context.withCGContext { cgContext in
                    draw(FrameCanvas(context: cgContext, size: size, origin: .topLeft))
                }
            }
            .aspectRatio(size.width / size.height, contentMode: .fit)
        }
    }
#endif
