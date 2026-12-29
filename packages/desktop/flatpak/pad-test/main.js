// Prints the gamepads that the page sees: the app for pad-test/run.sh
const { app, BrowserWindow } = require('electron')
const path = require('path')

app.whenReady().then(() => {
    const window = new BrowserWindow({ width: 400, height: 300 })
    window.webContents.on('console-message', (event) => console.log(event.message))
    window.loadFile(path.join(__dirname, 'index.html')).then(() => console.log('READY'))
})
app.on('window-all-closed', () => app.quit())
