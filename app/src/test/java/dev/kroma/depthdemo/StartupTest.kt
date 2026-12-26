package dev.kroma.depthdemo

import org.junit.Assert.assertNotNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class StartupTest {
    @Test
    fun activityStarts() {
        val controller = Robolectric.buildActivity(MainActivity::class.java).setup()
        assertNotNull(controller.get())
        // let the worker thread run; ORT native libs do not exist on the JVM and must be caught
        Thread.sleep(1500)
    }
}
