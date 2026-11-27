/*
 * Copyright 2024-2026 NXP
 * NXP Confidential and Proprietary. This software is owned or controlled by NXP and may only be used
 * strictly in accordance with the applicable license terms. By expressly accepting such terms or by
 * downloading, installing, activating and/or otherwise using the software, you are agreeing that you
 * have read, and that you agree to comply with and are bound by, such license terms. If you do not
 * agree to be bound by the applicable license terms, then you may not retain, install, activate or
 * otherwise use the software.
 */

#include <stdlib.h>
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include "TimeSeries.h"
float p_data[3 * 128] = {-26, -285, 4086, -67, -273, 4035, -75, 11, 4068, -24, 174, 4094, -22, -4, 4133, -16, -288, 4081,    -108, -219, 4013, -113, 62, 4065, -69, 223, 4108, -62, 37, 4122, -83, -221, 4067, -174, -155, 4018,    -166, 119, 4064, -95, 249, 4105, -39, 34, 4107, -112, -227, 4040, -150, -178, 4016, -131, 101, 4086,    -59, 171, 4120, 6, -89, 4134, -79, -317, 4088, -91, -240, 4078, -67, 63, 4140, -12, 138, 4145,    3, -93, 4165, -89, -284, 4092, -90, -166, 4063, -87, 159, 4123, -52, 217, 4134, -52, -25, 4139,    -116, -213, 4055, -120, -82, 4019, -104, 211, 4107, -82, 230, 4105, -82, -71, 4128, -70, -256, 4073,    -113, -110, 4044, -71, 151, 4134, -35, 139, 4143, -16, -157, 4146, -15, -330, 4122, -116, -175, 4052,    -55, 130, 4150, -27, 105, 4160, -3, -162, 4155, -27, -294, 4124, -124, -119, 4067, -37, 118, 4147,    -37, 93, 4160, -4, -178, 4175, -10, -310, 4139, -110, -141, 4079, -29, 128, 4147, -30, 92, 4166,    -13, -178, 4147, -13, -305, 4131, -112, -156, 4052, -41, 113, 4144, -24, 115, 4157, -27, -164, 4154,    -32, -304, 4111, -107, -168, 4043, -54, 117, 4128, -44, 135, 4135, -33, -140, 4144, -39, -284, 4099,    -107, -143, 4038, -70, 129, 4125, -34, 121, 4143, -25, -164, 4137, -13, -328, 4111, -107, -155, 4061,    -45, 120, 4149, -37, 109, 4165, -29, -157, 4148, -59, -265, 4122, -164, -51, 4052, -105, 213, 4126,    -69, 174, 4135, -70, -97, 4080, -139, -211, 4091, -177, -15, 4032, -140, 242, 4099, -56, 156, 4153,    -74, -142, 4079, -150, -230, 4069, -147, -43, 4047, -127, 198, 4084, -52, 110, 4145, -66, -153, 4067,    -149, -236, 4082, -144, -29, 4035, -139, 210, 4102, -55, 124, 4143, -69, -134, 4077, -154, -238, 4079,    -149, -27, 4053, -133, 221, 4104, -35, 117, 4174, -52, -188, 4099, -131, -302, 4097, -96, -75, 4082,    -60, 142, 4115, 11, 64, 4179, -50, -224, 4107, -106, -294, 4075, -68, -63, 4096, -69, 144, 4111,    6, 73, 4183, -65, -234, 4099, -115, -292, 4090, -74, -62, 4099, -72, 155, 4107, 4, 62, 4192,    -50, -215, 4075, -92, -280, 4090, -73, -59, 4080, -53, 149, 4118, 11, 78, 4171, -56, -228, 4086,    -96, -290, 4080, -75, -48, 4073, -63, 171, 4125, 9, 93, 4177, -54, -226, 4085, -98, -275, 4080,    -65, -46, 4076, -61, 159, 4109};
static void sample_data(float data_buffer[])
{
    /* Collect data and put them into the buffer */
}

const static tss_task_ops_t *p_tss_task_ops = NULL;

static int algo_init()
{
    p_tss_task_ops = tss_get_task_ops();

    if (p_tss_task_ops == NULL)
    {
        return -1;
    }
    if (p_tss_task_ops->task > TASK_FC || p_tss_task_ops->task < TASK_AD)
    {
        return -1;
    }
    return 0;
}

/*!
 * @brief Main function
 */
int main(void)
{
    tss_status status;
    float probability;

    assert(algo_init() == 0);

    const tss_algo_attribute_t *p_algo_attr = p_tss_task_ops->algo_attribute();
//    float *p_data = (float *)malloc(p_algo_attr->data_len * p_algo_attr->data_dim * sizeof(float));
//    assert(p_data != NULL);

    if (p_tss_task_ops->task == TASK_AD_ODL)
    {
        /*
         * It's also ok that input pre-learned knowledge stored in p_algo_attr->model_addr.
         * Here we use online learning to train the model with normal data samples.
         * Input NULL to skip pre-learned knowledge.
         */
        status = p_tss_task_ops->ad_odl_ops.init(NULL);
        if (status != TSS_SUCCESS)
        {
            /* Handle the initialization failure cases */
        }
        /*The learning number is customizable, but we recommend the number greater than TSS_RECOMMEND_LEARNING_SAMPLE_NUM to get better results.*/
        int learning_num = p_algo_attr->recommend_learning_num;
        for (int i = 0; i < learning_num; i++)
        {
//            sample_data(p_data);
            status = p_tss_task_ops->ad_odl_ops.learn(p_data);
            if (status != TSS_LEARNING_NOT_ENOUGH && status != TSS_RECOMMEND_LEARNING_DONE)
            {
                /* Handle the learning failure cases */
            }
        }
    }
    else
    {
        status = p_tss_task_ops->ad_ops.init();
    }

    if (status != TSS_SUCCESS)
    {
        /* Handle the initialization failure cases */
    }
    while (1)
    {
//        sample_data(p_data);
        if (p_tss_task_ops->task == TASK_AD_ODL)
        {
            status = p_tss_task_ops->ad_odl_ops.predict(p_data, &probability);
        }
        else
        {
            status = p_tss_task_ops->ad_ops.predict(p_data, &probability);
        }
        if (status != TSS_SUCCESS)
        {
            /* Handle the prediction failure cases */
        }
        /* Handle the prediction result */
    }
    return 0;
}