// A window that stays open: the app for quit-test/run.sh
const { app, BrowserWindow } = require('electron')

app.whenReady().then(() => {
    new BrowserWindow({ width: 400, height: 300 }).loadURL('data:text/html,<h1>quit test</h1>')
    console.log('READY')
})
app.on('window-all-closed', () => app.quit())
app.on('will-quit', () => console.log('NORMAL QUIT'))
