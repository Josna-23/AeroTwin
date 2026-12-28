import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import "./App.css";

function TurbineBlade() {
  return (
    <mesh rotation={[0, 0, -0.15]}>
      <boxGeometry args={[0.7, 3, 0.2]} />
      <meshStandardMaterial color="steelblue" />
    </mesh>
  );
}

function App() {
  return (
    <div className="app">
      <h1>AeroTwin</h1>
      <p>3D Turbine Blade Visualization</p>

      <div className="canvas-container">
        <Canvas camera={{ position: [4, 2, 6], fov: 50 }}>
          <ambientLight intensity={1.5} />

          <directionalLight
            position={[5, 5, 5]}
            intensity={2}
          />

          <TurbineBlade />

          <OrbitControls />

          <gridHelper args={[10, 10]} />
        </Canvas>
      </div>
    </div>
  );
}

export default App;