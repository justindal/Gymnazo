#if canImport(SwiftUI) && canImport(CoreGraphics)
    import SwiftUI
    import CoreGraphics
    import MLX

    /// SwiftUI view for rendering the CarRacing environment.
    public struct CarRacingView: View {
        let snapshot: CarRacingSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: CarRacingSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            Canvas { context, size in
                context.withCGContext { cgContext in
                    CarRacingRenderer.draw(
                        snapshot,
                        on: FrameCanvas(context: cgContext, size: size, origin: .topLeft)
                    )
                }
            }
            .frame(width: 600, height: 400)
        }
    }

    /// Renderer for producing CGImage outputs from CarRacing snapshots.
    ///
    /// Drawing uses CoreGraphics directly, so every method works on any thread.
    public struct CarRacingRenderer {

        /// Render the snapshot to a CGImage at the specified size.
        public static func render(snapshot: CarRacingSnapshot, size: CGSize) -> CGImage? {
            FrameCanvas.image(
                width: Int(size.width),
                height: Int(size.height),
                origin: .topLeft
            ) { canvas in
                draw(snapshot, on: canvas)
            }
        }

        /// Render the snapshot to rgb_array format (600x400).
        public static func renderRGBArray(snapshot: CarRacingSnapshot) -> CGImage? {
            return render(snapshot: snapshot, size: CGSize(width: 600, height: 400))
        }

        /// Render the snapshot to state_pixels format (96x96).
        public static func renderStatePixels(snapshot: CarRacingSnapshot) -> CGImage? {
            guard let fullImage = render(snapshot: snapshot, size: CGSize(width: 600, height: 400))
            else {
                return nil
            }
            return fullImage.scaled(to: CGSize(width: 96, height: 96))
        }

        /// Render the snapshot to an MLXArray observation in HWC format `[96, 96, 3]` uint8.
        public static func renderObservation(snapshot: CarRacingSnapshot) -> MLXArray? {
            guard let stateImage = renderStatePixels(snapshot: snapshot) else {
                return nil
            }
            return stateImage.toMLXArray()
        }

        /// Render the snapshot to the RGB bytes of a 96x96 observation in HWC order.
        public static func renderObservationBytes(snapshot: CarRacingSnapshot) -> [UInt8]? {
            guard let stateImage = renderStatePixels(snapshot: snapshot) else {
                return nil
            }
            return stateImage.rgbBytes()
        }

        /// Draws one frame on a canvas with a top-left origin.
        static func draw(_ snapshot: CarRacingSnapshot, on canvas: FrameCanvas) {
            canvas.fill(CGRect(origin: .zero, size: canvas.size), color(snapshot.bgColor))
            drawGrass(snapshot, on: canvas)
            drawRoad(snapshot, on: canvas)
            drawCar(snapshot, on: canvas)
            drawIndicators(snapshot, on: canvas)
        }

        private static func drawGrass(_ snapshot: CarRacingSnapshot, on canvas: FrameCanvas) {
            let grassColor = color(snapshot.grassColor)
            let grassDim = CGFloat(TrackConstants.grassDim)

            for column in stride(from: -20, through: 20, by: 2) {
                for row in stride(from: -20, through: 20, by: 2) {
                    let x = grassDim * CGFloat(column)
                    let y = grassDim * CGFloat(row)
                    let patch = [
                        CGPoint(x: x + grassDim, y: y),
                        CGPoint(x: x, y: y),
                        CGPoint(x: x, y: y + grassDim),
                        CGPoint(x: x + grassDim, y: y + grassDim),
                    ]
                    canvas.fill(
                        polygon: patch.map { project($0, snapshot, canvas.size) },
                        grassColor
                    )
                }
            }
        }

        private static func drawRoad(_ snapshot: CarRacingSnapshot, on canvas: FrameCanvas) {
            for (polygon, roadColor) in zip(snapshot.roadPoly, snapshot.roadColors) {
                let points = zip(polygon.0, polygon.1).map { x, y in
                    project(CGPoint(x: CGFloat(x), y: CGFloat(y)), snapshot, canvas.size)
                }
                canvas.fill(polygon: points, color(roadColor))
            }
        }

        private static func drawCar(_ snapshot: CarRacingSnapshot, on canvas: FrameCanvas) {
            let hull = [
                CarConstants.hullPoly1,
                CarConstants.hullPoly2,
                CarConstants.hullPoly3,
                CarConstants.hullPoly4,
            ]
            for polygon in hull {
                let points = place(
                    polygon,
                    x: snapshot.carX,
                    y: snapshot.carY,
                    angle: snapshot.carAngle
                )
                canvas.fill(polygon: points.map { project($0, snapshot, canvas.size) }, .red)
            }

            let tire: [(Float, Float)] = [
                (-CarConstants.wheelW, +CarConstants.wheelR),
                (+CarConstants.wheelW, +CarConstants.wheelR),
                (+CarConstants.wheelW, -CarConstants.wheelR),
                (-CarConstants.wheelW, -CarConstants.wheelR),
            ]
            for wheel in snapshot.wheelPositions {
                let points = place(tire, x: wheel.x, y: wheel.y, angle: wheel.angle)
                canvas.fill(polygon: points.map { project($0, snapshot, canvas.size) }, .black)
            }
        }

        private static func drawIndicators(
            _ snapshot: CarRacingSnapshot,
            on canvas: FrameCanvas
        ) {
            let size = canvas.size
            let barHeight = size.height * 0.125
            canvas.fill(
                CGRect(x: 0, y: size.height - barHeight, width: size.width, height: barHeight),
                .black
            )

            let s = size.width / 40
            let h = size.height / 40

            func fillVertical(place: Int, height: CGFloat, _ color: FrameColor) {
                let height = min(height, 4 * h)
                canvas.fill(
                    CGRect(
                        x: CGFloat(place) * s,
                        y: size.height - h - height,
                        width: s,
                        height: height
                    ),
                    color
                )
            }

            /// A negative width extends the bar to the left of `place`.
            func fillHorizontal(place: Int, width: CGFloat, _ color: FrameColor) {
                let bar = CGRect(
                    x: CGFloat(place) * s,
                    y: size.height - 4 * h,
                    width: width,
                    height: 2 * h
                )
                canvas.fill(bar.standardized, color)
            }

            fillVertical(place: 5, height: CGFloat(snapshot.trueSpeed) * 0.02 * h, .white)
            for (index, wheel) in snapshot.wheelPositions.enumerated() {
                fillVertical(
                    place: 7 + index,
                    height: abs(CGFloat(wheel.omega)) * 0.01 * h,
                    index < 2 ? .blue : FrameColor(51, 0, 255)
                )
            }
            fillHorizontal(place: 20, width: CGFloat(snapshot.steeringAngle) * -10 * s, .green)
            fillHorizontal(place: 30, width: CGFloat(snapshot.gyro) * -0.8 * s, .red)
        }

        /// Moves a car polygon from body units to world coordinates.
        private static func place(
            _ polygon: [(Float, Float)],
            x: Float,
            y: Float,
            angle: Float
        ) -> [CGPoint] {
            let scale = CGFloat(CarConstants.size)
            return polygon.map { point in
                CGPoint(x: CGFloat(point.0) * scale, y: CGFloat(point.1) * scale)
                    .rotated(by: CGFloat(angle))
                    .offset(CGFloat(x), CGFloat(y))
            }
        }

        /// Projects a world point into the camera that follows the car.
        private static func project(
            _ point: CGPoint,
            _ snapshot: CarRacingSnapshot,
            _ size: CGSize
        ) -> CGPoint {
            let zoom = CGFloat(snapshot.zoom)
            let rotated = point.rotated(by: CGFloat(-snapshot.carAngle))
            return CGPoint(
                x: rotated.x * zoom + CGFloat(snapshot.scrollX) + size.width / 2,
                y: size.height
                    - (rotated.y * zoom + CGFloat(snapshot.scrollY) + size.height / 4)
            )
        }

        private static func color(_ rgb: (Float, Float, Float)) -> FrameColor {
            FrameColor(
                red: CGFloat(min(rgb.0, 255)) / 255,
                green: CGFloat(min(rgb.1, 255)) / 255,
                blue: CGFloat(min(rgb.2, 255)) / 255
            )
        }
    }
#endif
