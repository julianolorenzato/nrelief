from pathlib import Path

import slangpy as spy

SHADERS_DIR = Path(__file__).resolve().parents[2] / "shaders"

device = spy.Device()

module = device.load_module(str(SHADERS_DIR / "newbie.slang"))


app = spy.App(device=device)
# window = spy.AppWindow(app=app)

window = spy.Window()
# window.
app.run()


class NewbieViewer(spy.AppWindow):
    def __init__(self, app: spy.App):
        super().__init__(app=app, width=200, mode=spy.WindowMode.normal)

        # self.program = 


if __name__ == "__main__":
    app = spy.App()
    _ = NewbieViewer(app)
    app.run()
