#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    /// Top-down `rgb_array` frames for MetroRunner.
    ///
    /// The horizontal axis is track distance relative to the runner (40 units behind to
    /// 560 ahead, 1 px per unit), and the vertical axis is the lateral position, with the
    /// three lanes at x = −20, 0 and 20.
    enum MetroRunnerImageRenderer {
        static let width = 600
        static let height = 400
        private static let lateralScale: CGFloat = 4
        private static let behind: CGFloat = 40
        private static let laneCenters: [CGFloat] = [-20, 0, 20]

        static func image(snapshot: MetroRunnerSnapshot) -> CGImage? {
            FrameCanvas.image(
                width: width,
                height: height,
                origin: .topLeft,
                background: FrameColor(46, 48, 56)
            ) { canvas in
                drawTrack(on: canvas)
                let ordered = snapshot.entities.sorted { $0.y < $1.y }
                for entity in ordered {
                    draw(entity, distance: snapshot.distance, on: canvas)
                }
                drawRunner(snapshot, on: canvas)
                drawHUD(snapshot, on: canvas)
            }
        }

        private static func screenX(z: Double, distance: Double) -> CGFloat {
            CGFloat(z - distance) + behind
        }

        private static func screenY(lateral x: Double) -> CGFloat {
            CGFloat(height) / 2 + CGFloat(x) * lateralScale
        }

        private static func drawTrack(on canvas: FrameCanvas) {
            for lane in laneCenters {
                let y = CGFloat(height) / 2 + lane * lateralScale
                canvas.fill(
                    CGRect(x: 0, y: y - 30, width: CGFloat(width), height: 60),
                    FrameColor(86, 74, 64)
                )
                for offset in [-12.0, 12.0] as [CGFloat] {
                    canvas.line(
                        from: CGPoint(x: 0, y: y + offset),
                        to: CGPoint(x: CGFloat(width), y: y + offset),
                        FrameColor(170, 170, 178),
                        width: 2
                    )
                }
            }
        }

        private static func color(for kind: MetroRunnerEntityKind) -> FrameColor {
            switch kind {
            case .train: return FrameColor(196, 64, 54)
            case .movingTrain: return FrameColor(232, 112, 40)
            case .platform: return FrameColor(120, 120, 132)
            case .ramp: return FrameColor(150, 110, 70)
            case .jump, .roll, .gate: return FrameColor(240, 200, 60)
            case .pillar, .signal, .dumpster, .bush, .powerbox: return FrameColor(90, 160, 90)
            case .coin: return FrameColor(255, 214, 10)
            case .magnet, .sneakers, .multiplier, .jetpack: return FrameColor(160, 90, 230)
            case .mystery, .key, .pogo: return FrameColor(60, 170, 230)
            case .unknown, .pickupAnchor: return FrameColor(200, 200, 200)
            }
        }

        private static func draw(
            _ entity: MetroRunnerEntitySnapshot,
            distance: Double,
            on canvas: FrameCanvas
        ) {
            let left = screenX(z: entity.z, distance: distance)
            let length = max(CGFloat(entity.depth), 2)
            guard left + length >= 0, left <= CGFloat(width) else { return }
            let center = screenY(lateral: entity.x)
            let breadth = max(CGFloat(entity.width) * lateralScale, 6)
            let fill = color(for: entity.kind)

            switch entity.kind {
            case .coin, .magnet, .sneakers, .multiplier, .jetpack, .mystery, .key, .pogo:
                let radius = min(breadth, 16) / 2
                canvas.fill(circle: CGPoint(x: left + length / 2, y: center), radius: radius, fill)
                canvas.stroke(
                    circle: CGPoint(x: left + length / 2, y: center),
                    radius: radius,
                    FrameColor.black.opacity(0.4)
                )
            case .pickupAnchor:
                return
            default:
                let rect = CGRect(x: left, y: center - breadth / 2, width: length, height: breadth)
                canvas.fill(roundedRect: rect, radius: 3, fill)
                canvas.stroke(roundedRect: rect, radius: 3, FrameColor.black.opacity(0.5))
                if entity.kind == .ramp {
                    canvas.line(
                        from: CGPoint(x: rect.minX, y: rect.maxY),
                        to: CGPoint(x: rect.maxX, y: rect.minY),
                        FrameColor.black.opacity(0.5),
                        width: 2
                    )
                }
            }
        }

        private static func drawRunner(_ snapshot: MetroRunnerSnapshot, on canvas: FrameCanvas) {
            let center = CGPoint(x: behind, y: screenY(lateral: snapshot.x))
            let lift = CGFloat(max(0, snapshot.y - snapshot.surface))
            let radius = (snapshot.rolling ? 7 : 10) + min(lift / 6, 8)
            let shadow = CGPoint(x: center.x + lift / 4, y: center.y + lift / 4)
            canvas.fill(circle: shadow, radius: radius, FrameColor.black.opacity(0.3))
            let fill = snapshot.dead ? FrameColor(220, 40, 40) : FrameColor(60, 200, 255)
            canvas.fill(circle: center, radius: radius, fill)
            canvas.stroke(circle: center, radius: radius, .white, width: 2)
        }

        private static func drawHUD(_ snapshot: MetroRunnerSnapshot, on canvas: FrameCanvas) {
            canvas.fill(CGRect(x: 0, y: 0, width: CGFloat(width), height: 28), FrameColor.black.opacity(0.55))
            canvas.text(
                "distance \(Int(snapshot.distance))   coins \(snapshot.coins)   score \(snapshot.score)",
                centeredAt: CGPoint(x: CGFloat(width) / 2, y: 14),
                size: 14,
                .white,
                bold: true
            )
        }
    }
#endif
