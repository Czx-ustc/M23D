import time
from config import make_cfg
from dataset import train_valid_data_loader
from loss import EvalFunction, OverallLoss, PointmaeLoss, MAELoss
from model import create_model
from vision3d.engine import EpochBasedTrainer
from vision3d.utils.optimizer import build_optimizer, build_scheduler

class Trainer(EpochBasedTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)

        # dataloader
        start_time = time.time()
        train_loader, val_loader, neighbor_limits = train_valid_data_loader(cfg)
        loading_time = time.time() - start_time
        self.log(f"Data loader created: {loading_time:.3f}s collapsed.", level="DEBUG")
        self.log(f"Calibrate neighbors: {neighbor_limits}.")
        self.register_loader(train_loader, val_loader)

        # model
        model = create_model(cfg)
        model = self.register_model(model)

        # optimizer, scheduler
        optimizer = build_optimizer(model, cfg)
        self.register_optimizer(optimizer)
        scheduler = build_scheduler(optimizer, cfg)
        self.register_scheduler(scheduler)

        # loss function, evaluator
        self.loss_func = OverallLoss(cfg)
        self.point_loss_func = PointmaeLoss(cfg)  # 初始化 PointmaeLoss
        self.mae_loss_func = MAELoss(cfg)         # 初始化 MAELoss
        self.eval_func = EvalFunction(cfg)

    def train_step(self, epoch, iteration, data_dict):
        output_dict = self.model(data_dict)
        loss_dict = self.loss_func(data_dict, output_dict)

        # 根据 epoch 确定使用的损失函数
        if epoch < 20:
            mae_loss = self.mae_loss_func(output_dict)
            loss_dict["mae_loss"] = mae_loss
            main_loss = mae_loss
        else:
            point_loss = self.point_loss_func(output_dict)
            loss_dict["point_loss"] = point_loss
            main_loss = point_loss

        # === RL policy loss 部分 ===
        if "imask_logprob" in output_dict and "pmask_logprob" in output_dict:
            # reward: 主任务 loss 越小越好
            reward = 1.0 / (main_loss.item() + 1e-6)

            # log_prob 平均
            logprob = (output_dict["imask_logprob"].mean() +
                    output_dict["pmask_logprob"].mean())

            policy_loss = -logprob * reward
            λ = 0.5  # 权重，可以调
            loss_dict["policy_loss"] = policy_loss
            main_loss = main_loss + λ * policy_loss

        loss_dict["total_loss"] = main_loss
        return output_dict, loss_dict


    def val_step(self, epoch, iteration, data_dict):
        output_dict = self.model(data_dict)
        loss_dict = self.loss_func(data_dict, output_dict)
        point_loss = self.point_loss_func(output_dict)
        mae_loss = self.mae_loss_func(output_dict)
        result_dict = self.eval_func(data_dict, output_dict)
        loss_dict.update(result_dict)
        return output_dict, loss_dict


def main():
    cfg = make_cfg()
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
